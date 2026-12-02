# yeseo 작업 메모

이 파일은 HandoA01(yeseo)이 Claude Code와 함께 작업하면서 겪은 기술적 어려움과 해결 방향을 기록한다.
코드보다 사람이 나중에 읽을 때 "왜 이렇게 했지?" 싶은 맥락을 남기는 용도.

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
