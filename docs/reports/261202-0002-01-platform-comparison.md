# 서빙 플랫폼 비교 (이슈 #102)

- 일시: 2026-12-02
- 작성: Claude (HandoA01 요청)
- 관련 TODO: 이슈 #102
- 관련 기능 ID: 서빙 인프라

## 요약

Modal / RunPod Serverless / 직접 GPU 서버를 MVP 기준으로 비교했다.
**MVP 추천: Modal** — Python-native 배포로 운영 부담이 가장 적고, Docker 이미지 없이도 FastAPI를 그대로 올릴 수 있다.
트래픽이 늘거나 GPU 비용이 문제가 되면 RunPod Serverless로 전환한다(Docker 이미지가 그대로 이동).

## 비교표

| 항목 | Modal | RunPod Serverless | 직접 GPU 서버 |
| --- | --- | --- | --- |
| **배포 방식** | Python SDK (`@modal.asgi_app`) 또는 Docker 이미지 | Docker 이미지 필수 | 클라우드 VM 또는 임대 서버 |
| **콜드 스타트** | ~10–20s (모델 로드 포함) | ~3–15s (FlashBoot 옵션 시 ~1s) | 없음 (항상 켜진 경우) |
| **GPU 가격** | A10G: ~$0.00111/s, A100 40GB: ~$0.00294/s | RTX 3090: ~$0.00019/s, A100 80GB: ~$0.00277/s | 임대 서버 기준 월 $80–300 고정 |
| **MVP 비용 (100 req/일, 2s/req)** | A10G 기준 ~$0.22/일 → ~$6.6/월 | RTX 3090 기준 ~$0.04/일 → ~$1.2/월 | 항상 켜진 GPU 서버 $80+/월 (유휴 포함) |
| **관리 부담** | 최소 (인프라 Serverless) | 중간 (Docker 레지스트리 + Worker 설정) | 높음 (OS, 모니터링, 스케일 직접) |
| **FastAPI 지원** | `modal.asgi_app` — 네이티브 | 엔트리포인트 직접 작성 필요 | 직접 Uvicorn 운영 |
| **무료 크레딧** | $30/월 | 없음 (최소 충전 필요) | 없음 |
| **Docker 호환** | 선택 (Python-native도 가능) | 필수 | 필수 |
| **플랫폼 종속성** | 중간 (Modal SDK 사용 시) | 낮음 (Docker 이미지 그대로 이동) | 없음 |

## 모델 로드 시간 (추정)

- DeepFashion2 YOLO 가중치: ~100–200 MB, 로드 ~3–5s
- FashionCLIP ViT-B/32: ~600 MB, 로드 ~10–15s
- 총 콜드 스타트 추정: **~15–25s**
- Modal / RunPod 모두 컨테이너 재사용(warm worker)으로 콜드 스타트를 줄일 수 있다.
- 현재 `app/main.py` lifespan에서 모델 미리 로드(`PRELOAD_MODELS=1`)하므로 warm 상태에서는 추론 시간만 발생한다.

## 주요 결정

| 결정 | 근거 |
| --- | --- |
| MVP: Modal | 무료 크레딧, Python-native FastAPI 지원, 운영 부담 최소. 소규모 트래픽에 최적 |
| 직접 GPU 서버 보류 | 고정 비용이 MVP 단계에 불필요. 하루 100 req 미만이면 Serverless가 훨씬 저렴 |
| RunPod 전환 조건 | 일 500 req 이상이거나 Modal 비용이 RunPod 대비 2배 이상이면 전환 검토 |

## Docker 배포 테스트 계획

Modal에서 실제 배포 테스트를 위한 최소 작업:

```bash
# 1. Modal 계정 생성 + 로그인
pip install modal
modal setup

# 2. Modal 배포 파일 작성 (modal_app.py — 아직 없음, 별도 이슈 필요)
#    @modal.asgi_app() 로 app = FastAPI() 를 감싸거나
#    기존 Dockerfile 그대로 @modal.Image.from_dockerfile() 사용

# 3. 콜드 스타트 포함 첫 요청 시간 측정
time curl -X POST https://<modal-endpoint>/v1/analyze ...
```

**이슈 #102 완료 조건 중 "실제 배포 테스트"와 "콜드 스타트 측정"은 `modal_app.py` 작성 후 직접 실행 필요.**

## 후속 작업

- Modal 배포 설정 파일(`modal_app.py`) 작성 — 별도 이슈 권장
- 콜드 스타트 포함 처음 요청 처리 시간 측정 후 02-specs.md §5 목표치 TBD 해소
- `02-specs.md` §1 서빙 플랫폼 TBD → Modal로 갱신 (이 PR에서 반영)
