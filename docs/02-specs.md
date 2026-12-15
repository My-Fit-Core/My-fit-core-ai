# 02. 기술 제약과 구현 규칙

> `TBD` 표시는 아직 팀 합의 전인 항목입니다. 에이전트는 임의로 정하지 말고 TODO의 "열린 질문"에 남깁니다.
> `[확인]` 표시는 회의 답변을 해석한 것이라 사람 확인이 필요한 항목입니다. 안건 번호는 10/12 회의 노션 페이지 기준입니다.

## 1. 시스템 구성

```
[앱] ──업로드──▶ [Supabase Storage]
  │
  └──▶ [백엔드 (Supabase + Vercel)] ──분석 요청(비동기, job)──▶ [AI 서버 (이 레포)]
                     ▲          └──────추천 요청(동기)──────▶       │
                     └──────────────── 분석 결과 콜백 ───────────────┘
```

- AI 서버는 GPU가 필요한 추론과 추천 계산을 담당한다. 인증(JWT), 날씨 수집·캐시, DB 저장은 백엔드 책임.
- 서빙 플랫폼: **Modal (MVP 기준)** — Python-native FastAPI 지원, 무료 크레딧 $30/월, 콜드 스타트 ~15–25s. 트래픽 증가 시 RunPod Serverless로 Docker 이미지 그대로 이전 가능. 비교 근거: `docs/reports/261202-0002-01-platform-comparison.md`. FastAPI + Docker 이미지 하나로 어디든 옮길 수 있게 유지한다.
- 결과 전달 방식: 분석은 비동기로 처리하고 결과를 백엔드에 **콜백**으로 보낸다 `[확인]`(10/12 회의 안건 4). 추천은 동기 응답(안건 2, 4).
- 콜백: 분석 요청마다 `callback_url`을 받는다. AI 서버 → 백엔드 콜백은 HMAC 서명을 붙이고, 키는 환경변수 `AI_CALLBACK_HMAC_SECRET`이다(11/25 백엔드 답변). 서명 대상·헤더 이름·시간 허용 범위는 `TBD`(제안: `X-AI-Timestamp` + `X-AI-Signature: sha256=<hex>`, 서명 대상 `timestamp + "." + 본문`, 5분). 제안대로 `app/callback.py`에 구현해 두었고, 백엔드 답에 맞춰 고친다. 콜백 실패 시 1·2초 간격으로 2번 더 보내고 로그만 남긴다.
- 백엔드 → AI 서버 인증: 공유 비밀키 헤더(11/25 백엔드 동의). 헤더 이름은 `TBD`(제안: `X-AI-Server-Secret`, `app/main.py`에 구현). 환경변수 `AI_SERVER_SECRET`이 비어 있으면 확인하지 않는다(개발용).

## 2. 기술 스택

| 영역 | 선택 | 비고 |
| --- | --- | --- |
| 언어 | Python 3.11 | PyTorch 호환성 기준 |
| 서빙 | FastAPI + Uvicorn | |
| 검출 | YOLO(DeepFashion2, `deepfashion2_yolov8s-seg.pt`) | 기본으로 결정. 부위 판정도 YOLO 클래스만 쓴다(`261108-0315-01-category-poc.md`). Grounding DINO는 보류. 근거는 `261108-0305-01-detection-segmentation-poc.md` |
| 분할·누끼 | YOLO 자체 마스크 + 구멍 메우기 | 기본으로 결정. SAM 2.1 tiny 추가 여부는 Flat Lay 사진에서 경계 품질 비교 후 결정 `TBD` |
| 태깅·임베딩 | 추구미 점수: FashionCLIP (zero-shot, 추구미별 보정). 소분류·속성·임베딩: Marqo-FashionSigLIP (12/04, `configs/attributes.yaml` `tagging.encoder`) | 근거 `261202-1700-02-siglip-full-compare.md`. 입력은 마스크 밖을 흰색으로 지우고 박스로 자른 사진(`261108-0315-01-category-poc.md`). 색상은 마스크 픽셀 k-means |
| 추천 | 규칙 기반 점수 함수 (`recommend/`) | GPU 불필요. AI 서버에서 실행, 동기 응답(10/12 회의 안건 2, 4) |
| LLM 코멘트 (P1) | Gemini Flash Lite (`gemini-flash-lite-latest`, `recommend/comment.py`) | 샘플 10개 품질 평가 완료(261202). 환경변수 `LLM_API_KEY` |
| 벡터 저장 | Supabase pgvector (백엔드 DB) | 분석 결과에 옷별 임베딩과 `embedding_model`을 담고, 백엔드가 등록한 옷과 연결해 저장한다(11/25 백엔드 답변). Marqo-FashionSigLIP(ViT-B/16), **768차원**, `embedding_model: marqo-fashion-siglip`, L2 정규화, 코사인 유사도(= 내적). 12/04 FashionCLIP(512차원)에서 바꿨다. 백엔드 확인 대기 |

- 패키지 버전: `requirements.txt`는 현재 버전으로 고정한다(10/12 회의 안건 10).

### 2-1. 왜 이 기술을 쓰는가 (12/02, 교수님 피드백 반영)

무겁거나 느린 선택에는 그 비용을 감수하는 이유를 적는다. 숫자의 측정 조건은 근거 Report에 있다. CPU 숫자는 개발용 노트북 기준이고, 서빙 GPU에서는 다시 잰다.

| 기술 | 맡은 일 | 왜 쓰는가 | 비용(무겁거나 느린 점) | 대안과 버린 이유 | 근거 |
| --- | --- | --- | --- | --- | --- |
| Python 3.11 + PyTorch | 모델 실행 | 검출·태깅 모델과 도구(ultralytics, transformers)가 모두 PyTorch 기반이다 | 설치 크기가 크다(GPU용 수 GB) | 다른 언어: 모델 생태계가 없다 | — |
| FastAPI + Uvicorn | AI 서버 API | 요청·응답 형식을 Pydantic으로 강제해 백엔드와의 계약(`app/schemas.py`)을 코드로 지킨다. 문서(OpenAPI)가 자동으로 나온다. 분석을 백그라운드로 돌리고 바로 응답할 수 있다 | 가볍다 | Django·Flask: 이 서버는 DB·화면이 없는 추론 API라 기능이 남는다(Django), 형식 검사를 따로 붙여야 한다(Flask) | — |
| 분석은 비동기 + 콜백(HMAC 서명) | 결과 전달 | 사진 한 장마다 사진 다운로드 → 검출 → 옷마다 태깅·누끼 업로드가 차례로 돈다(외부 저장소 왕복 포함). 요청을 붙잡지 않고 끝나면 백엔드에 알린다. 서명으로 위조된 결과를 막는다 | 구조가 동기보다 복잡하다(재시도·서명) | 동기 응답: 백엔드 요청이 오래 묶인다 | 10/12 회의 안건 4 |
| YOLOv8s-seg (DeepFashion2) | 사진 한 장에서 옷 여러 벌 찾기, 대분류, 누끼 마스크 | 모델 하나가 위치·종류(13종)·마스크를 한 번에 낸다. 작은(s) 모델이라 CPU에서도 장당 약 0.45초 | 아우터를 상의로 보는 일이 있다(아우터 정확도 61%). 신발·가방·액세서리는 못 찾는다. **DeepFashion2는 비상업 연구용 라이선스**다. 상업 서비스에는 쓰지 않는다. 비상업 출시가 "연구 목적"에 해당하는지는 학교 확인이 필요하다 `TBD` | Grounding DINO(문장으로 찾는 검출): YOLO 재현율(93%)이 충분해 보류. FashionCLIP으로 대분류 보정: 고친 수만큼 망쳐 미채택 | `261108-0305-01`, `261108-0315-01`, `261129-1901-01` |
| YOLO 마스크 + 구멍 메우기 | 누끼 | 검출할 때 같이 나와 **추가 시간이 0초**다 | 경계가 계단처럼 깨질 수 있다 | SAM 2.1 tiny: 착용 사진에서 IoU가 비슷한데(0.777 vs 0.769) 장당 4.6초 더 걸린다(MobileSAM 2.2초). 바닥 사진 비교 후 추가 여부 결정 `TBD`(위 표) | `261108-0305-01` |
| BiRefNet 경량판(후보, 아직 미적용) | 누끼 경계 다듬기 | 콜라주 사진에서 YOLO 경계가 깨지던 가죽 재킷이 매끈해졌고, 팀원이 바닥 사진 17장에서 정성적으로 개선을 확인했다(PR #146 댓글). 착용 사진에서도 YOLO보다 나빠지지 않은 유일한 후보(IoU 0.759 vs 0.756) | **무겁다.** CPU에서 옷 한 벌 7~10초(콜라주 3장, 옷 8벌 시험값이라 참고용). 넓힌 테두리로 옆 옷·피부 조각이 새로 붙는 경우도 있다. 서빙 GPU 속도와 바닥 사진(T1) 비교를 보고 정한다 `[결정: 사용자]` | U2Net-p·ISNet: 빠르지만 입은 사진에서 피부까지 따서 IoU 하락 | `261129-1646-01`(PR #146) |
| FashionCLIP (ViT-B/32) | 추구미 7종 점수(12/04부터. 그 전에는 소분류·속성·임베딩도) | 패션 사진으로 학습한 CLIP이라 **라벨 데이터 없이** 문장만 바꿔 추구미를 늘리고 고칠 수 있다(zero-shot). 요즘 레퍼런스 사진 추구미 1위 적중이 SigLIP보다 높아(보정 후 0.468) 추구미만 맡긴다 | 파라미터 약 1.5억 개로 검출기보다 무겁다. CPU에서 사진 한 장(옷 여러 벌) 약 0.33초. 핏(55%)·소재(50%)처럼 사진에서 애매한 속성은 약하다 | 속성마다 분류기 학습: 우리 서비스 기준 라벨 데이터가 없다. 학습형(linear probe)은 데이터가 생기면 비교 | `261108-0315-01`, `261126-0930-01`, `261125-1041-01`(0.33초) |
| Marqo-FashionSigLIP (ViT-B/16, Apache 2.0) | 소분류, 숨은 속성(재질·무늬·소매·핏), 임베딩 768차원(따라입기) — 12/04 | K-Fashion 확인용에서 소분류 상위 3·무늬·재질이 FashionCLIP보다 높다. 무늬·재질을 더 잘 봐 따라입기에 맞다 | FashionCLIP보다 계산이 약 3배(CPU 옷 한 벌 0.16 → 0.5초). 판정 문장·기준값은 FashionCLIP 기준이라 판정 비율이 낮다(재질 0.92 → 0.76) | 전부 SigLIP: 추구미 1위 적중이 낮아(보정 후 0.445~0.497, 여러 방법 시도라 낙관적) 추구미는 FashionCLIP 유지 | `261202-1700-02`, `261204-1020-01` |
| 색상 k-means | 대표 색 | 마스크 안 픽셀만으로 계산해 빠르고 설명하기 쉽다 | 조명에 따라 색이 달라질 수 있다 | — | — |
| 규칙 기반 점수 추천 (`recommend/`) | 코디 3세트 고르기 | 사용자 기록이 없는 처음부터 동작하고(콜드 스타트), "왜 이 코디인지" 설명할 수 있다. GPU 없이 즉시 계산된다. 오프숄더 위 아우터처럼 패션 상식을 규칙으로 바로 넣을 수 있다 | 좋아요·착용 기록을 아직 반영하지 못한다 | 학습형 추천: 사용자 기록이 쌓여야 가능하다 | 10/12 회의 안건 2, 4 |
| 어울림 점수(색 히스토그램 + 로지스틱 회귀) | 상의·하의 어울림 | CLIP 임베딩 쌍 모델과 성능이 비슷하면서 가볍고 설명하기 쉽다. 가중치 0으로 연결하고 바닥 사진 평가 후 조정(추천 담당 결정) | 착용 사진으로 만든 점수라 같은 사진의 조명·화질 단서가 섞였을 수 있다 | CLIP 쌍 모델: 같은 스타일끼리 비교 시 AUC가 비슷하다(시드 42: CLIP 0.786 / 색 0.790, 시드 7: 0.769 / 0.761). 무작위 쌍에서는 색이 조금 낮다(0.798 / 0.772 vs CLIP 0.815 / 0.795). 임베딩 512차원 쌍을 쓰는 만큼 더 무겁다 | `261125-1041-01` |
| Docker | 배포 | 서빙 위치가 정해지지 않아도(`TBD`) 같은 이미지로 옮길 수 있다 | 이미지가 크다(PyTorch·가중치) | — | — |

## 3. API 계약 (백엔드 ↔ AI 서버)

현재 버전: **v1 (초안, issue #114)**. 실제 정의는 `app/schemas.py`가 기준이고, 예시는 `docs/api-v1-examples.json`이다(테스트가 둘이 맞는지 확인). 이 섹션과 다르면 어긋남을 보고한다.

v1 요약
- `POST /v1/analyze`: 요청 `{job_id, image_url, callback_url, items[{client_item_key, upload_url, path?}], category?}` → 즉시 `{job_id, job_status}`. 결과(`AnalyzeResult`)는 `callback_url`로 보낸다.
  - `items`는 누끼 업로드 대상 1~6개. 검출된 옷을 신뢰도 높은 순으로 앞에서부터 배정한다.
  - `category`가 있으면(신발·가방 직접 등록) 검출 없이 사진 전체를 한 벌로 본다.
- 결과 옷마다: `client_item_key`, `cutout_path`, `bbox`(0~1), `category`, `subcategory`, `category_candidates`(상위 3), `colors`, `pattern`, `style_scores[{style_id, score}]`, 숨은 속성(`fit`, `off_shoulder`, `sleeve`, `material`, `details`), `embedding`.
  - `style_scores`는 스타일마다 따로 매긴 0~1 점수이며 합이 1이 아니다. `style_id`는 백엔드 style 테이블의 메인 스타일 id다.
  - 숨은 속성은 화면에 표시하지 않고 추천에만 쓴다. 불확실하면 `null`, `details`의 빈 목록은 "확인된 것 없음"이다. 값 목록은 `configs/attributes.yaml`.
- 결과 상태 `result_status`: `succeeded` / `partial_failed` / `failed`(아래 v1 합의 사항).
- `POST /v1/recommend`, `/v1/recommend/swap`: `{weather, main_style_id, sub_style_ids, wardrobe[...]}`. 옷장 아이템에는 분석 결과(소분류·스타일 점수·숨은 속성)와 사용자가 고른 `warmth`(선택)를 담는다.
  - 추구미 점수는 메인·보조 추구미의 가중합이다(`configs/recommend.yaml` `style_mix`, 보조가 없으면 메인 1.0, #106). 모르는 보조 `style_id`는 뺀다.
  - `/v1/recommend` 응답의 선택 필드(#106, 없어도 됨): 세트마다 `slots`(슬롯 → item_id), `aesthetic_score`, `weather_score`, `warmth`, 응답에 `target_warmth`([최소, 최대] 또는 null), `missing_weather`(값이 없던 weather 필드 이름). 백엔드가 추천 설명 문구를 만들 때 쓴다.
- 값 목록(카테고리·패턴·소재·디테일)은 문자열로 주고받는다. enum으로 받을지는 백엔드 확인 대기.
- 일일 추천 요청은 강수 종류를 `weather.precipitation_type`에 담는다. 옷의 `warmth`에는 `thin`, `normal`, `warm`, null을 쓸 수 있다. 이 필드는 생략할 수 있다. 각 추천 세트는 `item_ids`와 `score`를 반환한다.
- 따라입기는 항목별 `similarity`(0~1)와 전체 `rate`(0~100)를 반환한다. [실행 가능한 요청과 응답](api-v1-examples.json)의 따라입기 예시는 계산 확인용 두 성분을 사용한다. 실제 신규 의류는 같은 모델의 768차원 특징값을 사용한다.

### v1 합의 사항 (10/12 회의, 스키마 반영은 T6)

분석 요청·결과
- 카테고리는 대분류 `category`와 소분류 `subcategory` 두 필드로 나눈다. 점 표기(`top.knit`)는 쓰지 않는다(안건 7). 값 목록은 §4.
- 누끼 업로드: 백엔드가 원본 사진 URL과 누끼 업로드 URL을 발급해 요청에 담는다. AI 서버는 받은 URL로 누끼 PNG를 올리고, 결과에는 올린 파일 경로를 넣는다. 누끼 업로드 URL 개수가 사진 1장의 옷 수 상한이다(안건 8). 필드 이름은 v1 스키마(`items[].upload_url`, 결과 `cutout_path`)로 정했다(백엔드 확인 대기).
- 옷마다 `client_item_key`를 둔다. v1은 요청 `items[]`에 업로드 URL과 묶어 받는 것으로 가정했다. 부여 방식은 백엔드 확인 대기(T3).
- 결과 상태(안건 7)
  - `succeeded`: items ≥1, errors 0
  - `partial_failed`: items ≥1, errors ≥1. 실패한 옷은 errors에 `client_item_key`와 함께 넣는다
  - `failed`: items 0, errors ≥1
- 작업 상태: AI 서버는 대기·진행중·완료·실패 4개를 쓴다. 백엔드는 대기·진행·취소를 따로 관리한다(안건 7).
- 결과는 `items`와 `errors`를 함께 담는다. 에러 형식 `[확인]`(안건 8):
  ```json
  {"code": "NO_GARMENT_DETECTED", "message": "...", "client_item_key": null}
  ```
  사진 전체 오류는 `client_item_key`가 `null`이다. 재시도 여부는 백엔드가 판단한다.
- 에러 코드(백엔드 임시안) `[확인]`(안건 8)

  | 코드 | 재시도 | 쓰는 상황 |
  | --- | --- | --- |
  | `WORKER_TIMEOUT` | 가능 | 처리 시간 초과 |
  | `MODEL_UNAVAILABLE` | 가능 | 모델 로드 실패 |
  | `STORAGE_UNAVAILABLE` | 가능 | 사진 다운로드·누끼 업로드 실패 |
  | `INTERNAL_ERROR` | 가능 | 예상 못한 오류 |
  | `CALLBACK_TIMEOUT` | 가능 | 콜백 전달 실패 |
  | `NO_GARMENT_DETECTED` | 무의미 | 검출 0벌 |
  | `ANALYSIS_FAILED` | 무의미 | 분석 실패. 이미지 규격 위반도 우선 여기로 보낸다 `[확인]`. 전용 코드 필요 여부는 `TBD` |
  | `GARMENTS_OVERLAP` | 무의미 | 옷이 서로 가려 사진을 거절함. 새 사진이 필요하다(아래 옷 겹침 거절) |

- 옷 겹침 거절 (결정: 사용자 12/02, My-Fit-Core/My-fit-core-BE#11). 구현은 `app/pipeline/overlap.py`, 기준 값은 `configs/overlap.yaml`(초안).
  - 옷 한 벌의 가려진 면적이 그 옷 실루엣의 5%(`reject_ratio`) 이상이면 사진을 거절한다. 거절한 사진은 등록하지 않는다.
  - 여러 옷이 한 옷을 가리면 가려진 면적을 합집합으로 한 번만 센다.
  - 검사하지 않는 경우: 입은 사진(`is_worn_under`가 참인 하의·원피스가 있음), 사용자가 대분류를 고른 직접 등록(요청 `category`).
  - 검사 시점: 중복 검출 제거와 입은 사진 처리 뒤, 누끼 업로드와 태깅 전.
  - 거절 결과: `result_status: "failed"`, `items: []`, `errors`에 사진 전체 오류 1개(`code: GARMENTS_OVERLAP`, `client_item_key: null`).
  - 선택 필드 `overlaps`: 겹침에 관련된 옷마다 `{index, bbox, category, occluded_ratio, overlapped_by}`. `index`는 검출 순서(신뢰도 높은 순, 0부터)다. `bbox`는 `items[].bbox`와 같은 0~1 좌표다. `overlapped_by`는 이 옷을 가린 옷의 `index` 목록이다. 거절하지 않은 결과에서는 빈 목록이다.
  - 앱은 `overlaps`로 겹친 옷을 표시하고 새 사진을 요청한다.
  - 선택 필드를 더한 변경이라 기존 호출자는 그대로 동작한다. 그래서 API 버전은 `v1`을 유지한다.

- 임베딩은 분석 결과에 옷마다 담는다(11/25 백엔드 답변, §2).

### 입력 이미지 규칙

- 형식: JPEG/PNG/WebP. HEIC는 프론트에서 JPEG로 변환한다(10/12 회의 안건 9).
- 크기: 최대 20MB(안건 9). 프론트가 긴 변을 2048px 이하로 줄여 올리고, AI 서버는 그보다 크면 거절하지 않고 2048px로 줄인다(11/24 안건 6, 상한 2040/2048 표기는 확인 중). 긴 변이 8192px을 넘으면 디코딩 전에 거절한다. 짧은 변이 512px 미만이면 안내한다.
- 형식·용량 값은 `configs/image_input.yaml`에서 읽는다(안건 9). 검증 코드는 `app/pipeline/image_input.py`.
- 회전 보정과 EXIF 제거는 프론트에서 업로드 전에 하고, AI 서버도 한 번 더 확인한다(안건 9).

### 좌표 규칙

- `bbox`는 회전 보정된 이미지 기준 정규화 좌표(0~1)이며 `[x_min, y_min, x_max, y_max]` 순서다. 왼쪽 위가 (0, 0)이다(안건 9).
- v1 스키마(`app/schemas.py`)는 이 규칙대로 `bbox`를 0~1 float로 둔다.

### 추천 API (10/12 회의 안건 2, 3, 4)

추천(F-302)은 백엔드 7시 배치에서 AI 서버 API를 호출해 실행한다.
- `POST /v1/recommend`: 코디 세트 3종. `POST /v1/recommend/swap`: 슬롯 1개 대체 후보 랭킹(F-304).
- `POST /v1/recommend/daily` (12/02 추가, 기존 엔드포인트는 그대로): `{weather, style_ids(1~3), wardrobe}` → `{results[{style_id, sets, reasons}], review, llm_tokens}`. 1차 규칙이 추구미마다 후보 5개를 고르고, 2차 LLM(Gemini Flash-Lite)이 글로 바꾼 후보를 보고 3개를 고른다. 사진은 보내지 않는다. 사용자당 하루 1번(배치)에 추구미를 한 번에 묻는다. `review`가 `applied`가 아니면(키 없음·실패·답 못 읽음·4초 초과) 1차 결과 그대로다. 12/16부터 세트에 `/v1/recommend`와 같은 선택 필드(`slots`, `aesthetic_score`, `weather_score`, `warmth`)를 주고, 백엔드는 새벽 배치 대신 홈 추천 요청마다 이 엔드포인트를 부른다(추구미 순서는 사용자 선호 순으로 고정). `261202-1700-01-recommend-llm-review.md`, `261216-0450-01-daily-on-request.md`
- `POST /v1/wardrobe/gaps` (12/03 추가): `{main_style_id, sub_style_ids, wardrobe}` → `{gaps[{code, message, category, style_id, combos_now, combos_after, below_c, suggest, ...}]}`. 무엇이 없어서 코디·추천이 막히는지(모델·LLM 없음, 토큰 0). `code`: `no_base`, `few_items`, `no_heavy_outer`, `no_long_sleeve`, `style_category_empty`. `message`는 참고용이고 화면 문구는 프론트가 정한다. `recommend/gaps.py`
- 동기 응답이며 `job_id`가 없다.
- 백엔드가 날씨 + 추구미 + 옷장 목록을 한 요청에 담아 보낸다. AI 서버는 날씨를 조회하지 않고 DB에도 접근하지 않는다.
- 요청·응답 필드는 v1 스키마(§3 v1 요약)를 따른다. 옷장 아이템의 임베딩은 선택 필드다.

## 4. 데이터 기준 (configs/aesthetics.yaml, configs/categories.yaml)

- 사용자에게 보이는 추구미: **7종 확정**(2026-11-27): 미니멀·캐주얼·러블리/페미닌·걸리시 스트릿·Y2K/빈티지·오피스/클래식·보헤미안(`configs/style_ids.yaml`). 근거 `261127-0000-01-reference-style-eval.md`. 하위 태그는 하지 않는다(사용자 12/02, 프론트와 합의하지 않은 제안이라 뺌). 레퍼런스 사진 `labels.csv`의 `sub_tag` 칸은 기록으로만 남는다. 이전 기본 스타일 5개(페미닌, 스트리트, 미니멀, 빈티지 레이어드, 캐주얼)는 `configs/aesthetics.yaml`에 기록으로 남아 있다. 2026-11-09 기획 합의로 Y2K를 스트리트로 바꿨다(issue #44).
  - 캐주얼은 테마 없는 기본템(무지, 기본핏), 스트리트는 오버핏·그래픽·로고·카고·캡이다.
  - 우리 스트리트 ≠ K-Fashion 스트리트. K-Fashion 스트리트는 일상복에 가까워 캐주얼에 연결하고, 우리 스트리트는 K-Fashion 힙합·스포티에 연결한다(잠정, `261109-1840-01-base-styles.md`).
  - Y2K 같은 마이크로 트렌드는 2차 로드맵으로 미룬다. K-Fashion에 대응 스타일이 없어 이미지를 직접 모아야 한다.
- 추구미 점수
  - 코디 사진: FashionCLIP 프롬프트 세트 `outfit`의 점수를 `calibration.prior`(고정값)로 나눠 다시 합 1로 보정한다. 근거는 `docs/reports/261108-0230-01-aesthetic-display.md`.
  - v1부터 API 점수는 `style_scores`(스타일마다 따로 0~1, 합 1 아님)로 바뀐다(11/25 결정, 계산 방식은 태깅 수정에서). 아래는 v0 방식 기록이다.
  - 옷 한 벌(v0 `aesthetic_scores`): 프롬프트 세트 `item`을 쓰고 보정하지 않는다. `calibration_item.prior`는 기록만 한다. 근거는 `docs/reports/261110-0117-01-item-prompts.md`.
  - 옷 종류 쏠림(예: 청바지 → 캐주얼, 후드티 → 스트리트)은 MVP에서 그대로 둔다.
- 카테고리 체계: 대분류 `category`와 소분류 `subcategory` 두 필드(10/12 회의 안건 7). 백엔드 ERD enum과 반드시 동일하게 유지. 목록은 `configs/categories.yaml`에 둔다(현재 `category-taxonomy.md` 안 A 초안, 확정 아님).
  - 대분류 6종(백엔드 제안, 안건 7): `outerwear`, `top`, `bottom`, `shoes`, `bag`, `accessory`
  - 원피스(`dress`)를 대분류에 추가해 7종(11/25 안건 2-1 결정).
  - 소분류 목록: 안건 초안 그대로 확정(11/25 안건 2-2), `configs/categories.yaml`. 이후 #115에서 이너 소분류가 추가돼 백엔드·프론트 공유 필요. 12/06 모자를 대분류 `hat`(baseball_cap, bucket_hat, beanie, beret, wide_brim_hat)으로 옮겼다(백엔드 분류표 대분류 8종·소분류 36종). 백엔드 목록에 없는 AI 소분류: 이너 2종(#115), midi_skirt(11/27)
  - MVP 자동 검출은 의류(`top`, `bottom`, `outerwear`, `dress`)만(11/25 안건 2-4 A). 신발·가방·액세서리는 사용자가 카테고리를 골라 등록한다.
- 주 타겟이 1020대 여성이므로 원피스, 스커트 세부, 가방·액세서리를 세분화한다.

## 5. 성능 기준

| 항목 | 기준 | 상태 |
| --- | --- | --- |
| AI 추론 시간 | 사진 1장(옷 최대 6벌) 기준 2초 목표, 1.5초는 최적화 목표 | 확정(10/12 회의 안건 5). 서버 기동·이미지 다운로드/업로드 시간은 따로 측정 |
| 사용자 체감 시간 (업로드→결과 확인) | 추론 시간과 별도 지표(안건 5) | 목표치는 테스트 후 결정 `TBD` |
| 카테고리 분류 정확도 | 90% 이상 | 테스트셋·정답 체계 확정 후 측정 |
| 매칭률(%) 산정 | 코사인 유사도 → 0~100% 보정 방식 | `TBD` (P1) |

## 6. 추천 입력값

백엔드 날씨 snapshot 기준으로 사용한다(10/12 회의 안건 3).
- 받는 값: 기온, 강수 형태, 습도, 풍속, 강수확률
- 체감온도·미세먼지: 백엔드가 추가할 예정인 선택 값. 없으면 있는 값만으로 계산하고 결과에 표시한다.

추천 엔진이 지원해야 할 것
- 세트 3종 생성 (서로 다양성 확보)
- 특정 슬롯(예: 신발) 하나의 대체 후보 랭킹 — F-304가 P0
- TPO(출근, 데이트 등)는 1차 MVP에서 제외하고 2차에서 다룬다(안건 6).

## 7. 테스트 데이터

- 팀원이 직접 촬영한 Flat Lay 사진 20~30장 (2~6벌, 바닥/침대)
- 저장 위치: `TBD` (팀 공유 스토리지). 레포에는 커밋하지 않는다.

## 8. 코드 규칙

- 포맷터/린터: ruff
- 타입 힌트 사용, 요청/응답은 pydantic 모델로만 주고받는다.
- 모델은 서버 시작 시 1회 로드, 요청마다 로드하지 않는다.
- 비밀값은 환경변수로만 읽는다.
