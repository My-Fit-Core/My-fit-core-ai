# 옷 겹침 사진 거절 (GARMENTS_OVERLAP)

- 일시: 2026-12-02 14:00
- 작성: 백엔드 리드(Claude Code 작성), AI팀 검토 대기
- 관련 TODO: `docs/todo/garment-overlap-reject.md`
- 관련 기능 ID: F-201, F-202 (백엔드 이슈 My-Fit-Core/My-fit-core-BE#11)

## 요약

다른 옷에 가려진 옷이 있는 사진을 거절한다. 옷 한 벌의 가려진 면적이 그 옷 실루엣의 5% 이상이면 결과는 `failed`이고 오류 코드는 `GARMENTS_OVERLAP`이다.
결과의 새 선택 필드 `overlaps`가 겹친 옷을 알려 준다. 합성 마스크 테스트는 통과했다. 실제 사진 측정은 하지 않았다.

## 변경 내역

- `app/pipeline/overlap.py` (새 파일): 옷마다 실루엣을 추정하고 가려진 비율을 계산한다.
- `configs/overlap.yaml` (새 파일, 초안): `reject_ratio: 0.05`, `closing_kernel_ratio: 0.1`, `work_max_side: 256`.
- `app/pipeline/analyze.py`: `find_regions`가 중복 제거와 입은 사진 처리 뒤에 겹침을 검사한다. 거절하면 `JobError(GARMENTS_OVERLAP)`를 던진다. 누끼 업로드와 태깅은 하지 않는다.
- `app/schemas.py`: `ErrorCode.GARMENTS_OVERLAP`(재시도 무의미 그룹), `GarmentOverlap`, `AnalyzeResult.overlaps`(기본값 빈 목록).
- `tests/test_overlap.py` (새 파일): 합성 마스크 테스트 14개.
- `scripts/eval_overlap_masks.py` (새 파일): 저장한 마스크로 사진마다 가장 큰 가려진 비율을 출력한다.
- `docs/02-specs.md`, `docs/api-v1-examples.json`(`analyze_result_overlap`), `tests/test_schemas.py`.

## 계산 방법

YOLO 마스크는 보이는 픽셀만 덮는다. 옷 A가 옷 B 위에 있으면 두 마스크는 대부분 맞닿기만 한다. 그래서 마스크 교집합만 보면 가려진 면적을 적게 잡는다. 옷 i마다 다음을 계산한다.

1. 마스크를 줄인다. 긴 변이 `work_max_side`보다 크면 일정 간격으로 고른다.
2. 실루엣 `fill_i`를 추정한다.
   - 닫힘 연산: 정사각형 커널 한 변 = `closing_kernel_ratio` × sqrt(마스크 면적). 좁게 파인 곳을 메운다.
   - 가로지른 옷 메우기: 가로 또는 세로 한 줄에서 양쪽 끝이 옷 i이고 그 사이가 모두 다른 옷이면 그 사이를 넣는다.
   - 구멍 메우기: 옷 i 안쪽에 놓인 다른 옷 자리를 넣는다.
3. `hidden_i = (다른 옷 마스크의 합집합) ∩ fill_i`. 옷 i의 마스크와 겹친 다른 옷 픽셀도 센다.
4. `ratio_i = |hidden_i| / |fill_i|`. 어떤 옷이든 `ratio_i >= reject_ratio`이면 거절한다.

`overlaps`에는 기준을 넘은 옷과 그 옷을 가린 옷을 넣는다. `index`는 중복 제거 뒤 검출 순서(신뢰도 높은 순)다.

## 결과·측정치

- 합성 마스크 테스트: `tests/test_overlap.py` 14개 통과.
- 전체 테스트: 200개 통과, 6개 건너뜀, 1개 실패. 실패는 이 변경 전에도 있었다(`tests/test_eval_segmentation_kfashion.py`, `cv2` 없음).
- 속도: 2048×1536 마스크 6개를 0.15초에 계산했다(로컬 CPU, 1회 측정).
- 실제 사진 오거절률: 측정하지 않았다. 실제 사진과 마스크가 없다.

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
| --- | --- | --- |
| 기준 5%, 합집합으로 계산 | 사용자 결정(12/02). 측정 전에 정한 값이다 | 측정 후 다시 정한다 |
| 실루엣 = 닫힘 연산 + 가로지른 옷 메우기 + 구멍 메우기 | 옷 위에 다른 옷이 걸치면 넓게 파여 닫힘 연산만으로는 메우지 못한다 | 볼록 껍질: 바지 다리 사이·소매와 몸판 사이 틈을 가려진 것으로 센다 |
| 입은 사진은 검사하지 않음 | 사용자 결정. 상의가 하의를 덮는 것이 자연스럽다. 기존 `is_worn_under`를 쓴다 | 겹친 쌍만 빼기: 결정 범위를 넘는다 |
| 직접 등록(`category`)은 검사하지 않음 | 사용자 결정. 한 벌만 등록한다 | — |
| API 버전 `v1` 유지 | 선택 필드와 오류 코드만 더했다. 기존 호출자는 그대로 동작한다 | v2: 깨지는 변경이 없어 올리지 않았다. AGENTS.md는 스키마 변경 때 버전을 올리라고 한다. AI팀 확인이 필요하다 |
| 새 패키지 없음(numpy만 사용) | 기본 설치에 opencv·scipy가 없다 | opencv `morphologyEx`·`floodFill`: 더 빠르지만 의존성이 늘어난다 |

## 한계

- 옷의 모서리만 가린 옷은 놓칠 수 있다. 한쪽 끝에만 옷 i가 있고 닫힘 커널보다 넓으면 메우지 못한다.
- 바지 다리 사이 틈을 다른 옷이 양쪽 다리에 닿게 꽉 채우면 가려진 것으로 센다.
- `is_worn_under`는 바운딩 박스로만 판단한다. 바닥 사진에서 상의와 하의가 위아래로 붙어 있으면 입은 사진으로 보고 검사를 건너뛴다.
- `overlapped_by`는 실루엣에 한 픽셀이라도 닿은 옷을 모두 넣는다.

## 후속 작업

- 실제 바닥 사진의 마스크를 저장하고 `scripts/eval_overlap_masks.py`로 오거절률을 잰다.
- AI팀 확인: 5% 기준, 실루엣 추정 방법, 입은 사진 건너뛰기, API 버전 `v1` 유지.
- 백엔드·앱: `GARMENTS_OVERLAP`과 `overlaps`로 겹친 옷 표시와 재촬영 안내.
