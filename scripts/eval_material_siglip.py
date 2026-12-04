"""재질 판정: FashionCLIP(지금) vs Marqo-FashionSigLIP (12/02, 사용자 요청 "재질만 돌려보자").

- 옷: scripts/eval_item_attributes_kfashion.py와 같은 표본·자르기(K-Fashion 착용 사진, seed42 / seed7_ex42).
  같은 순서로 다시 잘라 FashionCLIP 캐시(cache.npz)와 짝을 맞춘다(개수가 다르면 멈춘다)
- 문장: configs/attributes.yaml tagging.material.prompts 그대로(두 모델 같은 문장, 다듬지 않음)
- 정답: K-Fashion 소재 라벨(여러 개면 그중 하나면 맞음). 라벨 없는 옷은 뺀다
- 지표: 전부 판정했을 때 정확도, 서비스 기준(1위 확률 min_prob 이상만 판정)의 판정 비율·정확도, 재질별 재현율
- 시간: 옷 한 벌 이미지 인코딩(CPU, 첫 벌 제외)

    pip install open_clip_torch   # 실험용
    python scripts/eval_material_siglip.py --data-dir <K-Fashion validation> --detector <yolo .pt>
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_category_kfashion import crop
from scripts.eval_item_attributes_kfashion import load_part_labels
from scripts.eval_kfashion_styles import ROOT, open_images
from scripts.eval_segmentation_kfashion import detect, load_image, match_boxes, pick_samples

SIGLIP = "hf-hub:Marqo/marqo-fashionSigLIP"
SETS = {"seed42": dict(seed=42, exclude=None), "seed7_ex42": dict(seed=7, exclude="seed42")}


def crops_for(name, data_dir, detector):
    """eval_item_attributes_kfashion.collect와 같은 순서로 옷을 잘라 (meta, crops)를 돌려준다."""
    cfg = SETS[name]
    exclude = set()
    if cfg["exclude"]:
        ex = json.loads((ROOT / f"outputs/item_attributes/{cfg['exclude']}/items_meta.json").read_text(encoding="utf-8"))
        exclude = {m["image_id"] for m in ex}
    images, samples = pick_samples(data_dir, None, cfg["seed"], min_parts=1, per_style=20, exclude_ids=exclude)
    detections, _ = detect(detector, images, samples, "cpu", 0.25)
    crops = []
    with open_images(images) as archive:
        for sample, det in zip(samples, detections):
            if det is None:
                continue
            image = load_image(archive, sample)
            matched = match_boxes([p["box"] for p in sample["parts"]], det["boxes"])
            for j in matched:
                if j is not None:
                    crops.append(crop(image, det["boxes"][j], det["masks"][j] if det["masks"] else None))
    meta = json.loads((ROOT / f"outputs/item_attributes/{name}/items_meta.json").read_text(encoding="utf-8"))
    meta = [m for m in meta if m["matched"]]
    if len(meta) != len(crops):
        raise SystemExit(f"{name}: 캐시 {len(meta)}벌과 다시 자른 {len(crops)}벌이 다르다")
    return meta, crops


def score(probs, keys, meta, min_prob):
    rows = [(probs[i], m["material"]) for i, m in enumerate(meta) if m["material_labeled"]]
    pred = [keys[int(p.argmax())] for p, _ in rows]
    ok = [p in t for p, (_, t) in zip(pred, rows)]
    decided = [p.max() >= min_prob for p, _ in rows]
    by_truth = Counter()
    hit = Counter()
    for p, (_, t) in zip(pred, rows):
        for x in t:
            by_truth[x] += 1
            hit[x] += p == x
    return {
        "n": len(rows),
        "acc_all": float(np.mean(ok)),
        "coverage": float(np.mean(decided)),
        "acc_when_decided": float(np.mean([o for o, d in zip(ok, decided) if d])) if any(decided) else None,
        "recall_by_material": {k: f"{hit[k]}/{v}" for k, v in by_truth.most_common()},
        "pred_counts": dict(Counter(pred).most_common()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--detector", type=Path, required=True)
    args = ap.parse_args()

    import open_clip
    import torch

    from app.pipeline import tagging

    _, _, attr = tagging._load_configs()
    mat = attr["material"]
    keys, texts = list(mat["prompts"]), list(mat["prompts"].values())

    clip_model, clip_proc = tagging.load_tagger()
    clip_scale = float(clip_model.logit_scale.detach().exp())
    clip_text = tagging._text_feats(tuple(texts))
    sig, _, sig_pre = open_clip.create_model_and_transforms(SIGLIP)
    sig.eval()
    tok = open_clip.get_tokenizer(SIGLIP)
    with torch.no_grad():
        sig_text = sig.encode_text(tok(texts), normalize=True).numpy()
    sig_scale = float(sig.logit_scale.exp())

    result = {"prompts": mat["prompts"], "min_prob": mat["min_prob"]}
    for name in SETS:
        meta, crops = crops_for(name, args.data_dir, args.detector)
        clip_emb = np.load(ROOT / f"outputs/item_attributes/{name}/cache.npz")["emb"]
        t_clip, t_sig, sig_emb = [], [], []
        with torch.no_grad():
            for k, img in enumerate(crops):
                t = time.perf_counter()
                sig_emb.append(sig.encode_image(sig_pre(img).unsqueeze(0), normalize=True)[0].numpy())
                t_sig.append(time.perf_counter() - t)
                if k < 30:  # FashionCLIP 시간은 30벌만(임베딩은 캐시를 쓴다). 캐시와 같은 옷인지도 확인한다
                    t = time.perf_counter()
                    e = tagging._encode_image(clip_model, clip_proc, img)[0]
                    t_clip.append(time.perf_counter() - t)
                    if float(e @ clip_emb[meta[k]["emb"]]) < 0.99:
                        raise SystemExit(f"{name}: {k}번째 옷이 캐시와 다르다(순서 어긋남)")
                print(f"{name} {k + 1}/{len(crops)}", end="\r", flush=True)
        sig_emb = np.stack(sig_emb)

        def softmax(x):
            e = np.exp(x - x.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)

        p_clip = softmax(clip_scale * clip_emb[[m["emb"] for m in meta]] @ clip_text.T)
        p_sig = softmax(sig_scale * sig_emb @ sig_text.T)
        result[name] = {
            "fashionclip": score(p_clip, keys, meta, mat["min_prob"]),
            "siglip": score(p_sig, keys, meta, mat["min_prob"]),
            "sec_per_item": {"fashionclip": float(np.median(t_clip[1:])), "siglip": float(np.median(t_sig[1:]))},
        }
        r = result[name]
        print(f"\n[{name}] n={r['siglip']['n']}  전부 판정 정확도 FashionCLIP {r['fashionclip']['acc_all']:.3f} / SigLIP {r['siglip']['acc_all']:.3f}  "
              f"| 서비스 기준 FashionCLIP {r['fashionclip']['coverage']:.2f}·{r['fashionclip']['acc_when_decided']:.3f} / "
              f"SigLIP {r['siglip']['coverage']:.2f}·{r['siglip']['acc_when_decided'] or 0:.3f}  "
              f"| 옷 한 벌 {r['sec_per_item']['fashionclip']:.3f}s / {r['sec_per_item']['siglip']:.3f}s", flush=True)
    out = ROOT / "outputs/item_attributes/material_siglip.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
