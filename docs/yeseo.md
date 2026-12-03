# yeseo 작업 메모

이 파일은 HandoA01(yeseo)이 Claude Code와 함께 작업하면서 겪은 기술적 어려움과 해결 방향을 기록한다.
코드보다 사람이 나중에 읽을 때 "왜 이렇게 했지?" 싶은 맥락을 남기는 용도.

---

## 2026-12-03 — 악세서리 누끼 파이프라인 통합 (이슈 #144)

### 뭘 하려 했나

YOLO(DeepFashion2)에 없는 악세서리(모자·가방·신발)를 누끼 따는 기능을 파이프라인에 추가. yolos-fashionpedia로 bbox 검출 → rembg로 실제 마스크 추출.

### 문제 1 — Gemini SDK 혼용

`scripts/exp_gemini_mask.py`에서 `from google import genai`(신 SDK)를 썼는데, 설치된 건 `google-generativeai`(구 SDK). import 에러로 실험 스크립트가 죽었다.

**해결:** `import google.generativeai as genai` + `genai.configure(api_key=...)` + `genai.GenerativeModel(...)` 패턴으로 교체.

참고: 현재 환경에 설치된 SDK 확인 방법:
```bash
pip show google-generativeai google-genai 2>/dev/null | grep -E "^Name|^Version"
```

### 문제 2 — 콜백 서버 타임아웃 (E2E HTTP 테스트)

E2E 테스트 시 콜백을 받을 임시 HTTP 서버를 `python -m http.server`로 띄웠는데, PUT 요청을 지원 안 해서 `501 Unsupported method ('PUT')` 에러. 또 rembg 977MB 모델 로드 + 추론이 60~90초 걸려서 테스트 스크립트가 콜백 수신 전에 죽는 문제도 있었다.

**해결:**
- `do_PUT` 핸들러를 추가한 커스텀 HTTPServer 클래스 작성
- 서버를 테스트 스크립트와 별도로 background에서 먼저 띄워 놓고 유지

```python
class _Handler(BaseHTTPRequestHandler):
    def do_POST(self): ...
    def do_PUT(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.send_response(200)
        self.end_headers()
```

### 문제 3 — macOS NSException (pytest tests/ 전체 실행)

`pytest tests/`로 전체 테스트를 돌리면 onnxruntime + torch MPS 충돌로 NSException이 터지며 프로세스가 죽는다. 단, 개별 파일(`pytest tests/test_detection.py` 등)은 정상 통과.

**해결 없음 — 선행 이슈**: 이 브랜치 도입 전부터 존재하던 문제. 개별 파일 단위로 테스트하면 된다.

### 문제 4 — develop 머지 충돌 (detect_accessories vs detect_accessory)

PR #152 머지 시 develop에 `detect_accessories()`(bbox 직사각형 마스크)가 추가되어 충돌. 우리 `detect_accessory()`(rembg 마스크)와 중복.

**해결 — 아키텍처 결정:**
- `detect_accessory()` (rembg) 유지, `detect_accessories()` 제거
- `detect_all()` = DeepFashion2 의류만 반환
- 악세서리는 `find_regions()`에서 `req.category in {"accessory", "bag", "shoes"}` 조건으로만 `detect_accessory()` 호출

중복 검출 없이 두 경로가 분리됨.

### 관련 파일

- `app/pipeline/detection.py` — `detect_accessory()`, `_bbox_to_full_mask()`, `detect_all()`
- `app/pipeline/analyze.py` — `find_regions()` 내 악세서리 분기 (line 122~126)
- `scripts/exp_gemini_mask.py`, `scripts/exp_accessory_seg.py` — 실험 스크립트

---

## 2026-12-02 — 가방 소분류 평가 로컬 실행 환경 이슈

### 뭘 하려 했나

`~/Desktop/bag/` 이미지 16장으로 현행 가방 소분류(4종) 태깅이 잘 되는지, 그리고 회의 제안 8종으로 바꾸면 정확도가 어떻게 달라지는지 로컬에서 테스트하려 했다.

### 첫 번째 문제 — `transformers` 없음

`scripts/eval_bag_subcategory.py`를 시스템 Python 3.13으로 돌렸더니 `transformers` 모듈 없음. 프로젝트에 venv가 없어서 sealion 프로젝트 venv(`/Users/yeseo/orca/workspaces/My-fit-core-ai/sealion/.venv`)를 빌려 썼다.

### 두 번째 문제 — MPS crash (exit code 134)

sealion venv의 torch 2.15 + macOS 14.5(Darwin 23.5)에서 `tagging.py`의 `_get_device()`가 MPS를 선택하고, MPS linear 연산에서 `-[MPSNDArray arrayViewWithShape:strides:]` ObjC 예외로 프로세스가 죽었다.

**시도한 것들:**
1. `PYTORCH_ENABLE_MPS_FALLBACK=1` — MPS 폴백이지 비활성화가 아니라 소용없었다.
2. `torch.backends.mps.is_available = lambda: False` — transformers 5.24가 `is_available.__wrapped__` 속성을 체크해서 `AttributeError`로 죽었다.
3. 올바른 패치: `__wrapped__`를 보존한 채로 교체.

```python
orig = torch.backends.mps.is_available
def _mps_disabled() -> bool:
    return False
_mps_disabled.__wrapped__ = orig.__wrapped__
torch.backends.mps.is_available = _mps_disabled
```

이후 MPS 선택은 막혔으나 여전히 SIGBUS(exit code 138)로 죽었다.

### 세 번째 문제 — fashion-clip config 호환성

원인: `patrickjohncyh/fashion-clip`의 `config.json`이 transformers 4.26 형식으로 저장되어 있었고(`"transformers_version": "4.26.1"`), transformers 5.24가 이 config로 모델을 초기화하면 forward pass에서 SIGBUS가 발생했다.

`openai/clip-vit-base-patch32`(transformers 5.24 호환 config)를 먼저 로드한 뒤 fashion-clip의 가중치를 주입하면 정상 동작함을 확인했다.

```python
from transformers import CLIPModel, CLIPProcessor
from safetensors.torch import load_file

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cpu").eval()
fc_weights = load_file("~/.cache/huggingface/hub/.../model.safetensors", device="cpu")
model.load_state_dict(fc_weights, strict=False)
processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
```

이 패치를 `eval_bag_subcategory.py`에서 `load_tagger`를 monkey-patch하는 방식으로 적용했다.

### 교훈

- medaka 프로젝트는 venv가 없다. 로컬 평가 스크립트를 돌리려면 sealion venv를 빌리거나 별도 venv를 만들어야 한다.
- torch 2.15 + transformers 5.24 + macOS 14.5 조합에서 `fashion-clip` 추론이 깨진다. Modal(운영 환경)은 Linux CUDA라 무관하지만, 로컬 테스트 시 위 패치가 필요하다.
- `transformers`가 `torch.backends.mps.is_available`의 `__wrapped__` 속성을 직접 참조한다. 단순 lambda 교체는 안 되고 속성을 보존해야 한다.

### 관련 파일

- `scripts/eval_bag_subcategory.py` — 위 패치가 적용된 평가 스크립트
- `docs/reports/261202-1032-01-bag-subcategory-eval.md` — 평가 결과 리포트
