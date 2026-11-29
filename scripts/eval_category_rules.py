"""대분류·하의 소분류 보정 규칙을 저장해 둔 옷 임베딩으로 잰다 (#99 후속, 11/29).

입력: scripts/eval_item_attributes_kfashion.py가 만든 outputs/item_attributes/<폴더>/ (items_meta.json, cache.npz).
모델 없이 FashionCLIP 텍스트 특징만 다시 계산한다. 다듬기용(seed42)에서 기준값을 고르고 확인용(seed7_ex42)에서 잰다.

규칙 A (아우터 구제): 검출기가 상의·원피스라고 한 옷에서, 아우터 소분류 문장 최고 logit이
  검출기 대분류 소분류 문장 최고 logit보다 margin 이상 높으면 아우터로 바꾼다.
  11/08 "FashionCLIP이 아우터라 하면 아우터" 규칙은 고침 15 / 망침 44로 나빴다(261108-0315). 그보다 좁은 규칙이다
규칙 B (하의 소분류): 검출기 클래스로 소분류 후보를 좁힌다. trousers → 긴 바지(jeans·slacks),
  shorts → shorts, skirt → 치마 3종(서비스는 1위만 이 안에서 고르고 후보 3개는 다른 소분류로 채운다). 정답: K-Fashion 카테고리 + 기장

    python scripts/eval_category_rules.py --data-dir <K-Fashion validation>
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import tagging
from scripts.eval_item_attributes_kfashion import load_part_labels
from scripts.eval_kfashion_styles import ROOT

TUNE, CHECK = "seed42", "seed7_ex42"
RESCUE_FROM = {"top", "dress"}
BOTTOM_BY_DF2 = {"trousers": {"jeans", "slacks"}, "shorts": {"shorts"},
                 "skirt": {"mini_skirt", "midi_skirt", "long_skirt"}}
# K-Fashion 하의 기장 → 긴 바지인지 반바지인지 (팬츠·청바지·조거·래깅스)
PANTS_LEN = {"미니": "shorts", "니렝스": "shorts", "하프": "shorts", "미디": "long", "발목": "long", "롱": "long", "맥시": "long"}
SKIRT_LEN = {"미니": "mini_skirt", "니렝스": "mini_skirt", "미디": "midi_skirt", "롱": "long_skirt", "맥시": "long_skirt"}


def load(name):
    d = ROOT / "outputs/item_attributes" / name
    meta = [m for m in json.loads((d / "items_meta.json").read_text(encoding="utf-8")) if m["matched"]]
    emb = np.load(d / "cache.npz")["emb"]
    return meta, emb


def sub_logits(emb, meta, categories, prompts, scale):
    """옷마다 {(대분류, 소분류): logit}."""
    keys = [(c, s) for c, subs in categories.items() for s in subs]
    texts = [prompts.get(s) or [f"a photo of a {s.replace('_', ' ')}"] for _, s in keys]
    feats = [tagging._text_feats(tuple(t)) for t in texts]
    out = []
    for m in meta:
        img = emb[m["emb"]]
        out.append({k: float(scale * (f @ img).mean()) for k, f in zip(keys, feats)})
    return out


def rule_a(meta, logits, margin):
    pred = []
    for m, lg in zip(meta, logits):
        cat = m["pred_category"]
        if cat in RESCUE_FROM:
            own = max(v for (c, _), v in lg.items() if c == cat)
            outer = max(v for (c, _), v in lg.items() if c == "outerwear")
            if outer - own >= margin:
                cat = "outerwear"
        pred.append(cat)
    return pred


def score_a(meta, pred):
    base = [m["pred_category"] for m in meta]
    truth = [m["category"] for m in meta]
    fixed = sum(b != t and p == t for b, p, t in zip(base, pred, truth))
    broke = sum(b == t and p != t for b, p, t in zip(base, pred, truth))
    return {"n": len(meta), "acc_before": float(np.mean([b == t for b, t in zip(base, truth)])),
            "acc_after": float(np.mean([p == t for p, t in zip(pred, truth)])), "fixed": fixed, "broke": broke,
            "outerwear_recall_before": _recall(base, truth, "outerwear"), "outerwear_recall_after": _recall(pred, truth, "outerwear")}


def _recall(pred, truth, c):
    idx = [i for i, t in enumerate(truth) if t == c]
    return float(np.mean([pred[i] == c for i in idx])) if idx else None


def bottom_truth(m, labels):
    lab = labels.get(m["image_id"], {}).get("하의", {})
    kf, length = lab.get("카테고리"), lab.get("기장")
    if kf == "스커트":
        return SKIRT_LEN.get(length)
    if kf == "청바지":
        return "shorts" if PANTS_LEN.get(length) == "shorts" else "jeans"
    if kf in ("팬츠", "조거팬츠", "래깅스"):
        return {"shorts": "shorts", "long": "slacks"}.get(PANTS_LEN.get(length))
    return None


def rule_b(meta, logits, labels, use_df2):
    rows = []
    for m, lg in zip(meta, logits):
        if m["category"] != "bottom" or m["pred_category"] != "bottom":
            continue
        t = bottom_truth(m, labels)
        if t is None:
            continue
        allowed = BOTTOM_BY_DF2.get(m["df2"]) if use_df2 else None
        cands = {s: v for (c, s), v in lg.items() if c == "bottom" and (allowed is None or s in allowed)}
        p = max(cands, key=cands.get)
        rows.append((t, p, m["df2"]))
    acc = float(np.mean([t == p for t, p, _ in rows]))
    errs = Counter((t, p) for t, p, _ in rows if t != p).most_common(8)
    return {"n": len(rows), "top1": acc, "errors": [f"{t}→{p} {n}" for (t, p), n in errs]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    args = ap.parse_args()

    model, _ = tagging.load_tagger()
    scale = float(model.logit_scale.detach().exp())
    _, categories, attr_cfg = tagging._load_configs()
    prompts = attr_cfg.get("subcategory", {}).get("prompts", {})
    result = {}
    sets = {}
    for name in (TUNE, CHECK):
        meta, emb = load(name)
        labels = load_part_labels(args.data_dir, {m["image_id"] for m in meta})
        sets[name] = (meta, sub_logits(emb, meta, categories, prompts, scale), labels)

    # 규칙 A: 다듬기용에서 margin 고르기 (정확도 최대, 같으면 큰 margin)
    meta, lg, _ = sets[TUNE]
    sweep = {round(mg, 2): score_a(meta, rule_a(meta, lg, mg)) for mg in np.arange(-1.0, 4.01, 0.25)}
    best = max(sweep, key=lambda k: (sweep[k]["acc_after"], k))
    result["rule_a"] = {"sweep_tune": sweep, "margin": best,
                        "tune": sweep[best], "check": score_a(sets[CHECK][0], rule_a(sets[CHECK][0], sets[CHECK][1], best))}
    result["rule_b"] = {name: {"now": rule_b(*sets[name], use_df2=False), "df2": rule_b(*sets[name], use_df2=True)}
                        for name in (TUNE, CHECK)}
    out = ROOT / "outputs/item_attributes/category_rules.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    a = result["rule_a"]
    print(f"[A] margin {best}: 다듬기 {a['tune']['acc_before']:.3f}→{a['tune']['acc_after']:.3f} (고침 {a['tune']['fixed']}, 망침 {a['tune']['broke']})"
          f" | 확인 {a['check']['acc_before']:.3f}→{a['check']['acc_after']:.3f} (고침 {a['check']['fixed']}, 망침 {a['check']['broke']})"
          f" 아우터 재현율 {a['check']['outerwear_recall_before']:.2f}→{a['check']['outerwear_recall_after']:.2f}")
    for name, r in result["rule_b"].items():
        print(f"[B] {name} n={r['now']['n']}: 지금 {r['now']['top1']:.3f} → 검출기로 좁힘 {r['df2']['top1']:.3f}")
        print("    지금 오류", r["now"]["errors"], "\n    좁힌 뒤 오류", r["df2"]["errors"])


if __name__ == "__main__":
    main()
