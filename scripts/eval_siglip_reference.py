"""요즘 레퍼런스 사진에서 옷 한 벌 추구미 판정: FashionCLIP vs Marqo-FashionSigLIP (12/02).

옷은 tune_item_reference.reference_items와 같은 방식(분석 파이프라인 find_regions → 마스크 밖 흰색 크롭)으로 자른다.
문장은 서비스 configs/styles.yaml 그대로. 정답은 그 사진의 7종 칸. 레퍼런스 사진은 내부 평가용(레포 밖).

    python scripts/eval_siglip_reference.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import siglip_encoder
from scripts.eval_reference_styles import KEYS, ROOT, evaluate, load_reference
from scripts.tune_item_reference import reference_items


def main():
    from app.pipeline import tagging

    styles = {s["key"]: s["prompts"] for s in yaml.safe_load((ROOT / "configs/styles.yaml").read_text(encoding="utf-8"))["styles"]}
    rows, truth = load_reference()
    clip_emb, clip_photo = reference_items(rows, ROOT / "outputs/reference_eval/item_cache_fc_1202.npz")  # 지금 파이프라인으로 다시 자름(11/27 캐시는 #142 전)
    clip_model, _ = tagging.load_tagger()
    clip_scale = float(clip_model.logit_scale.detach().exp())

    clip_text = tagging._text_feats
    orig_encode = tagging._encode_image
    tagging._encode_image = lambda m, p, img: siglip_encoder.encode_image(img)
    try:
        sig_emb, sig_photo = reference_items(rows, ROOT / "outputs/reference_eval/item_cache_siglip.npz")
    finally:
        tagging._encode_image = orig_encode

    result = {}
    for name, emb, photo, text, scale in (
        ("fashionclip", clip_emb, clip_photo, clip_text, clip_scale),
        ("siglip", sig_emb, sig_photo, siglip_encoder.text_feats, siglip_encoder.scale()),
    ):
        scores = np.stack([(scale * emb @ text(tuple(styles[k])).T).mean(1) for k in KEYS], 1)
        result[name] = {"n_items": len(emb), "n_photos": len(set(photo.tolist())), **evaluate(scores, truth[photo])}
        r = result[name]
        print(f"[{name}] 옷 {r['n_items']}벌(사진 {r['n_photos']}장) 1위 적중 {r['hit_mean']:.3f} AUC {r['auc_mean']:.3f}")
    (ROOT / "outputs/reference_eval/siglip_compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
