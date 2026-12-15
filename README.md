# MyFit AI Server

MyFit:Core의 AI 서버입니다. 사진 속 여러 벌의 의류 검출·누끼·태깅, 날씨와 추구미에 맞춘 코디 추천, '내 옷장으로 따라입기' 유사도 검색을 담당합니다. 백엔드(Supabase + Vercel)는 별도 레포이며, 이 서버는 백엔드가 비동기로 호출하는 추론 API를 제공합니다.

**처음 오셨다면 [AGENTS.md](AGENTS.md)부터 읽어주세요.** 사람과 AI 에이전트 모두 같은 규칙을 따릅니다.

## 실행 환경

- Python 3.11
- 사진 분석: GPU 권장(개발은 RTX 4060 8GB, 배포는 Modal T4). CPU에서도 동작하지만 느립니다.
- 추천·따라입기 API는 모델 없이 동작합니다.

## 1. 빠른 시작 (모델 없이, GPU 불필요)

```bash
python3.11 -m venv .venv         # Windows: py -3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

- 헬스체크: http://localhost:8000/health (`models`가 `unavailable`이면 모델 없이 실행 중)
- API 문서: http://localhost:8000/docs
- 이 상태에서는 추천(`/v1/recommend`, `/v1/recommend/daily`, `/v1/recommend/swap`), 옷장 빈틈 분석(`/v1/wardrobe/gaps`), 따라입기(`/v1/follow`)를 확인할 수 있습니다. 사진 분석(`/v1/analyze`)은 2번 설정이 필요합니다.

## 2. 사진 분석까지 실행 (모델 포함)

```bash
pip install -r requirements-ml.txt     # torch, ultralytics, transformers, open_clip_torch, rembg 등
python scripts/download_weights.py     # 검출 가중치를 weights/에 받고 sha256을 확인
uvicorn app.main:app
```

- 검출 가중치(`deepfashion2_yolov8s-seg.pt`)만 스크립트로 받습니다. FashionCLIP, Marqo-FashionSigLIP, YOLOS-Fashionpedia, rembg 모델은 처음 실행할 때 Hugging Face 등에서 자동으로 내려받습니다.
- 서버를 켤 때 모델을 한 번 불러오고 판정 문장 임베딩을 미리 계산합니다(CPU에서 1~2분). 끄려면 `.env`에 `PRELOAD_MODELS=0`을 넣습니다.
- GPU에서 쓰려면 CUDA에 맞는 PyTorch를 먼저 설치합니다. 예: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

## 3. 환경 변수 (`.env`)

`.env.example`을 복사해 씁니다. 실제 값은 커밋하지 않습니다.

| 변수 | 용도 | 비워 두면 |
| --- | --- | --- |
| `AI_SERVER_SECRET` | 백엔드 → AI 서버 요청 인증(`X-AI-Server-Secret` 헤더) | 인증 없이 열림(개발용, 배포 시 반드시 설정) |
| `AI_CALLBACK_HMAC_SECRET` | 분석 결과 콜백의 HMAC 서명 키 | 서명 없이 전송 |
| `DETECTOR_WEIGHTS` | 검출 가중치 경로 | `weights/deepfashion2_yolov8s-seg.pt` |
| `HF_TOKEN` | Hugging Face 모델 다운로드 | 공개 모델은 없어도 됨 |
| `GEMINI_API_KEY` | 추천 2차 LLM 검수·코멘트 | LLM 단계를 건너뛰고 규칙 결과만 반환 |
| `AIHUB_API_KEY` | K-Fashion 평가 데이터 다운로드([docs/04-kfashion-validation.md](docs/04-kfashion-validation.md)) | 평가 스크립트만 영향 |

## 4. 테스트

```bash
pytest          # 모델·가중치가 필요한 통합 테스트는 없으면 건너뜀
ruff check .
```

## 5. 배포 (Modal, GPU)

```bash
modal run modal_app.py::download_weights   # 최초 1회: 가중치와 모델을 Volume에 저장
modal deploy modal_app.py
```

`main` 브랜치에 머지되면 GitHub Actions가 Modal에 자동 배포합니다. 비밀값은 Modal Secret `myfit-ai-secrets`에 둡니다.

## 6. 주요 API

| 메서드 | 경로 | 내용 |
| --- | --- | --- |
| GET | `/health` | 상태와 모델 로드 여부 |
| POST | `/v1/analyze` | 사진 분석 접수(비동기). 결과는 백엔드 콜백 URL로 전송 |
| POST | `/v1/recommend` | 날씨·추구미 코디 추천 |
| POST | `/v1/recommend/daily` | 하루 추천(규칙 후보 → LLM 검수) |
| POST | `/v1/recommend/swap` | 코디 속 한 벌 교체 후보 |
| POST | `/v1/recommend/comment` | 코디 한 줄 코멘트(LLM) |
| POST | `/v1/wardrobe/gaps` | 옷장 빈틈 분석 |
| POST | `/v1/follow` | 따라입기(내 옷장에서 비슷한 옷 찾기) |

요청·응답 형식은 [docs/02-specs.md](docs/02-specs.md)와 [docs/api-v1-examples.json](docs/api-v1-examples.json)에 있습니다.

## 7. 외부 모델·라이브러리 출처

이 레포는 아래 모델과 라이브러리를 가져와 사용합니다. 모델 가중치는 레포에 포함하지 않고 실행 시 각 출처에서 내려받습니다. 라이선스는 각 출처의 모델 카드·저장소를 따릅니다.

| 이름 | 용도 | 출처 | 비고 |
| --- | --- | --- | --- |
| YOLOv8s-seg (DeepFashion2 학습 가중치) | 상의·하의·원피스·아우터 검출, 누끼 마스크 | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) | DeepFashion2 데이터셋은 비상업 연구용 라이선스. 비상업 서비스로만 사용 |
| Ultralytics | YOLO 실행 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| FashionCLIP | 추구미 7종 점수 | [patrickjohncyh/fashion-clip](https://huggingface.co/patrickjohncyh/fashion-clip) | |
| Marqo-FashionSigLIP | 소분류·속성 판정, 768차원 임베딩 | [Marqo/marqo-fashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) | Apache 2.0 |
| OpenCLIP | SigLIP 실행 | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) | |
| YOLOS-Fashionpedia | 신발·가방·모자·액세서리 검출 | [valentinafeve/yolos-fashionpedia](https://huggingface.co/valentinafeve/yolos-fashionpedia) | |
| rembg (u2net) | 신발·가방·모자·액세서리 누끼 | [danielgatis/rembg](https://github.com/danielgatis/rembg) | MIT |
| Hugging Face Transformers | FashionCLIP·YOLOS 실행 | [huggingface/transformers](https://github.com/huggingface/transformers) | |
| Gemini API (`gemini-flash-lite-latest`) | 추천 2차 검수, 코디 코멘트 | [Google AI for Developers](https://ai.google.dev/) | API 호출만 사용 |
| FastAPI, Pydantic, scikit-learn, OpenCV 등 | 서버, 형식 검사, 색 추출 | `requirements.txt`, `requirements-ml.txt` | |

평가에 쓴 K-Fashion 데이터(AI Hub)와 레퍼런스 사진은 레포에 포함하지 않습니다.

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/03-product-plan.md](docs/03-product-plan.md) | 무엇을, 왜 |
| [docs/02-specs.md](docs/02-specs.md) | 기술 제약, 백엔드와의 API 계약 |
| [docs/01-folder-architecture.md](docs/01-folder-architecture.md) | 폴더 구조와 책임 |
| [docs/todo/00-todo-list.md](docs/todo/00-todo-list.md) | 할 일 |
| [docs/reports/](docs/reports/) | 완료한 일, 주요 결정과 실험 수치 |

## 노트북 커밋 전 설정 (최초 1회)

```bash
pip install nbstripout
nbstripout --install
```

## 관련 레포

- 백엔드: (링크 추가 예정)
