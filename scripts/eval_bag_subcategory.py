"""바탕화면 bag 폴더 이미지로 가방 소분류 분류 확인.

    python scripts/eval_bag_subcategory.py ~/Desktop/bag

각 이미지에 대해 1위 소분류와 상위 3개 후보 + 점수를 출력한다.
"""

import functools
import sys
from pathlib import Path

import numpy as np

# torch 2.15 + macOS 23.5: MPS arrayViewWithShape 버그 우회 — CPU 강제
# transformers가 __wrapped__ 속성을 체크하므로 보존해야 한다
import torch
_orig = torch.backends.mps.is_available
def _mps_disabled() -> bool:
    return False
_mps_disabled.__wrapped__ = _orig.__wrapped__  # type: ignore[attr-defined]
torch.backends.mps.is_available = _mps_disabled  # type: ignore[method-assign]

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.pipeline.tagging as _tagging

# fashion-clip config이 transformers 4.26 형식이라 5.24에서 SIGBUS 발생.
# openai/clip-vit-base-patch32(5.24 호환 config)를 베이스로 쓰고 fashion-clip weights 주입.
def _patched_load_tagger():
    from transformers import CLIPModel, CLIPProcessor
    from safetensors.torch import load_file

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cpu").eval()
    fc_weights = load_file(
        Path.home() / ".cache/huggingface/hub/models--patrickjohncyh--fashion-clip"
        "/snapshots/7e3ba62ce16b379a1ab479346b66f192e76f51b7/model.safetensors",
        device="cpu",
    )
    model.load_state_dict(fc_weights, strict=False)
    processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
    return model, processor

_tagging.load_tagger = functools.cache(_patched_load_tagger)  # type: ignore[method-assign]

from app.pipeline.tagging import _category_candidates, _encode_image, _load_configs, _Scorer, crop_item, load_tagger

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

BAG_4 = ["shoulder_bag", "tote_bag", "backpack", "crossbody_bag"]
BAG_8 = ["mini_bag", "shoulder_bag", "tote_bag", "backpack", "crossbody_bag", "bucket_bag", "waist_bag", "clutch"]


def _classify_bag(img: Image.Image, subs: list[str]) -> list[dict]:
    """주어진 소분류 목록으로 가방 소분류 후보 반환."""
    styles_cfg, categories, attr_cfg = _load_configs()
    model, processor = load_tagger()
    scale = float(model.logit_scale.detach().exp())
    w, h = img.size
    mask = np.ones((h, w), dtype=np.uint8)
    img_feat = _encode_image(model, processor, crop_item(img, (0, 0, w, h), mask))
    sc = _Scorer(img_feat, scale)
    sub_prompts = attr_cfg.get("subcategory", {}).get("prompts", {})
    cats = {"bag": subs}
    return _category_candidates(sc, cats, "bag", sub_prompts)


def run(folder: Path) -> None:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        print(f"이미지 없음: {folder}")
        return

    counts4: dict[str, int] = {}
    counts8: dict[str, int] = {}
    changed = 0

    print(f"{'파일':<12} {'4종 1위':<18} {'8종 1위':<18} {'변경?'}")
    print("-" * 65)

    for path in images:
        img = Image.open(path).convert("RGB")
        r4 = _classify_bag(img, BAG_4)
        r8 = _classify_bag(img, BAG_8)
        t4 = r4[0]["subcategory"]
        t8 = r8[0]["subcategory"]
        counts4[t4] = counts4.get(t4, 0) + 1
        counts8[t8] = counts8.get(t8, 0) + 1
        flag = "← 변경" if t4 != t8 else ""
        if t4 != t8:
            changed += 1
        s4 = f"{t4}({r4[0]['score']*100:.0f}%)"
        s8 = f"{t8}({r8[0]['score']*100:.0f}%)"
        print(f"{path.name:<12} {s4:<18} {s8:<18} {flag}")

    print(f"\n변경된 이미지: {changed}/{len(images)}장")

    print("\n[4종 집계]")
    for sub, n in sorted(counts4.items(), key=lambda x: -x[1]):
        print(f"  {sub}: {n}장")

    print("\n[8종 집계]")
    for sub, n in sorted(counts8.items(), key=lambda x: -x[1]):
        print(f"  {sub}: {n}장")

    # 8종에서 신규 카테고리 쏠림 확인
    new_subs = set(BAG_8) - set(BAG_4)
    new_hits = sum(counts8.get(s, 0) for s in new_subs)
    if new_hits:
        print(f"\n신규 소분류 선택: {new_hits}장")
        for s in new_subs:
            if counts8.get(s, 0):
                print(f"  {s}: {counts8[s]}장")
    else:
        print("\n신규 소분류(mini_bag/bucket_bag/waist_bag/clutch)로 간 이미지: 0장")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Desktop" / "bag"
    run(folder)
