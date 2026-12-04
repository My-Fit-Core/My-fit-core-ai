"""추구미별 점수 기준선(configs/styles.yaml independent_score.calibration)을 구한다 (12/04).

요즘 레퍼런스 사진의 옷(지금 파이프라인으로 자른 FashionCLIP 임베딩)에서, 다듬기용 절반(split_mask)의
추구미별 평균 logit − 7종 평균. 서비스는 이 값을 추구미 logit에서 뺀다(추구미 안 순서는 그대로, 추구미끼리 높이만 맞춤).
확인용 절반 1위 적중·AUC도 같이 출력한다.

    python scripts/calibrate_styles.py [--cache outputs/reference_eval/item_cache_fc_1202.npz]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_reference_styles import KEYS, ROOT, evaluate, load_reference, split_mask
from scripts.tune_item_reference import reference_items
from scripts.tune_style_prompts import encode_texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/reference_eval/item_cache_fc_1202.npz")
    args = ap.parse_args()
    rows, truth = load_reference()
    emb, photo = reference_items(rows, args.cache)
    tune, t = split_mask(rows)[photo], truth[photo]
    styles = {s["key"]: s["prompts"] for s in yaml.safe_load((ROOT / "configs/styles.yaml").read_text(encoding="utf-8"))["styles"]}
    cols = []
    for k in KEYS:
        scale, feats = encode_texts(styles[k])
        cols.append((scale * emb @ feats.T).mean(1))
    S = np.stack(cols, 1)
    m = S[tune].mean(0)
    bias = np.round(m - m.mean(), 2)
    print("calibration:", "{" + ", ".join(f"{k}: {b:g}" for k, b in zip(KEYS, bias)) + "}")
    for label, X in (("보정 전", S), ("보정 후", S - bias)):
        r = evaluate(X, t, ~tune)
        print(f"{label} 확인용(옷 {int((~tune).sum())}벌) 1위 적중 {r['hit_mean']:.3f} AUC {r['auc_mean']:.3f}")


if __name__ == "__main__":
    main()
