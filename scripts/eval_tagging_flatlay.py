"""F-203 태깅 대분류 정확도 — Flat Lay 폴더 기준.

ground truth = 폴더 이름 (top / bottom / outerwear / shoes / bag / accessory / ...)
폴더 이름이 categories.yaml 대분류와 다를 때는 FOLDER_ALIASES로 매핑한다.
태거에 category 힌트 없이 돌려 대분류 예측 정확도를 측정한다.

    python scripts/eval_tagging_flatlay.py --dir ~/Desktop/"Flat Lay"
    python scripts/eval_tagging_flatlay.py --dir ~/Desktop/"Flat Lay 누끼"
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_DIR = Path.home() / "Desktop" / "Flat Lay"

import functools
import os

# Apple Silicon MPS 크래시 우회: torch import 전에 is_available을 False로 고정
# lru_cache 래퍼로 교체해야 torch 내부 __wrapped__ 체크가 통과된다
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
try:
    import torch
    if hasattr(torch.backends, "mps"):
        torch.backends.mps.is_available = functools.lru_cache(maxsize=None)(lambda: False)
except ImportError:
    pass

# categories.yaml 대분류와 다른 폴더 이름 매핑 (hat은 accessory의 소분류)
FOLDER_ALIASES: dict[str, str] = {
    "hat": "accessory",
}


def _mask_from_image(image: Image.Image) -> np.ndarray:
    """RGBA이면 알파 채널, RGB이면 전체 True."""
    if image.mode == "RGBA":
        return np.array(image.getchannel("A")) > 128
    h, w = image.size[1], image.size[0]
    return np.ones((h, w), dtype=bool)


def run(root: Path) -> None:
    from app.pipeline.tagging import tag_item

    cat_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if not cat_dirs:
        sys.exit(f"카테고리 폴더 없음: {root}")

    rows = []
    for cat_dir in cat_dirs:
        truth = FOLDER_ALIASES.get(cat_dir.name, cat_dir.name)
        images = sorted(cat_dir.glob("*.png")) + sorted(cat_dir.glob("*.jpg")) + sorted(cat_dir.glob("*.jpeg"))
        if not images:
            continue
        print(f"\n[{truth}] {len(images)}개")
        for img_path in images:
            image = Image.open(img_path)
            mask = _mask_from_image(image)
            rgb = image.convert("RGB")
            w, h = rgb.size
            result = tag_item(rgb, (0.0, 0.0, float(w), float(h)), mask)
            correct = result.category == truth
            rows.append({"truth": truth, "pred": result.category, "correct": correct, "sub": result.subcategory})
            mark = "✓" if correct else "✗"
            print(f"  {mark} pred={result.category:12s} sub={result.subcategory or '?':18s}  {img_path.name}")

    if not rows:
        sys.exit("평가할 이미지 없음")

    total = len(rows)
    correct = sum(r["correct"] for r in rows)
    print(f"\n━━━ 결과 ━━━")
    print(f"전체 정확도: {correct}/{total} = {correct / total * 100:.1f}%")

    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cat[r["truth"]].append(r["correct"])

    print("\n카테고리별:")
    for cat, vals in sorted(by_cat.items()):
        n, c = len(vals), sum(vals)
        bar = "█" * c + "░" * (n - c)
        print(f"  {cat:12s} {c:2d}/{n:2d}  {bar}")

    errors = [r for r in rows if not r["correct"]]
    if errors:
        print(f"\n오분류 {len(errors)}개:")
        for r in errors:
            print(f"  truth={r['truth']:12s} pred={r['pred']:12s} sub={r['sub'] or '?'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="누끼 폴더 경로")
    args = parser.parse_args()
    run(Path(args.dir).expanduser())
