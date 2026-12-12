"""상의 소분류 판정 문장 다듬기 (11/29). 블라우스 쏠림·티셔츠 흩어짐(261129-1901) 대응.

사용자 기준(11/29): 블라우스·셔츠는 목 부분(깃), 니트는 재질(짜임), 맨투맨은 소매 끝(시보리)을 본다.
그 기준으로 쓴 후보 문장(POOL)에서 소분류마다 문장 1~2개를 고른다.

- 입력: outputs/item_attributes/{seed42, seed7_ex42}의 옷 임베딩(K-Fashion 착용 사진). 모델 없이 텍스트 특징만 계산
- 대상: 정답·검출기 대분류가 모두 상의이고 정답 소분류가 있는 옷(티셔츠·셔츠·블라우스·니트·후드)
- 목표: 다듬기용(seed42) 소분류별 재현율 평균. 확인용(seed7_ex42)에서 잰다
- K-Fashion에는 맨투맨 카테고리가 없어 긴소매 맨투맨이 "티셔츠"로 라벨된다. 그래서 티셔츠 정답을 맨투맨으로 본 것도
  따로 센다(느슨한 기준). 고르는 목표는 엄격한 기준이다
- 이너 소분류(팀원 #115)와 민소매 문장은 바꾸지 않는다

    python scripts/tune_top_prompts.py
"""

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import tagging
from scripts.eval_category_rules import CHECK, TUNE, load
from scripts.eval_kfashion_styles import ROOT

TUNED = ["tshirt", "shirt", "blouse", "knit", "hoodie", "sweatshirt"]
POOL = {
    "tshirt": [
        "a plain jersey t-shirt with a round crew neck and no collar",
        "a casual cotton tee with simple hemmed sleeves",
        "a long sleeve t-shirt made of thin cotton jersey",
        "a graphic print t-shirt",
    ],
    "shirt": [
        "a shirt with a pointed collar and a collar stand",
        "a button-down shirt with a structured collar and cuffs",
        "a striped or plain dress shirt with a collar",
    ],
    "blouse": [
        "a blouse with a soft round or v neckline and no stiff collar",
        "a blouse with ruffles, frills or a bow at the neck",
        "a flowy blouse made of chiffon or silky fabric",
    ],
    "knit": [
        "a sweater with a visible knitted texture",
        "a chunky cable knit sweater",
        "a fine-gauge knit pullover",
    ],
    "hoodie": ["a sweatshirt with a hood and drawstrings"],
    "sweatshirt": [
        "a sweatshirt with ribbed cuffs and a ribbed hem",
        "a thick fleece pullover with ribbed sleeve ends",
    ],
}


def items(name):
    meta, emb = load(name)
    keep = [m for m in meta if m["category"] == "top" and m["pred_category"] == "top" and m["subcategory"]]
    return keep, np.stack([emb[m["emb"]] for m in keep])


def evaluate(meta, emb, subs, feats, scale):
    """subs: 상의 소분류 목록, feats: 소분류별 문장 특징 (k, D)."""
    logits = np.stack([scale * (emb @ f.T).mean(1) for f in feats], 1)
    pred = [subs[i] for i in logits.argmax(1)]
    truth = [m["subcategory"] for m in meta]
    recall = {}
    for s in sorted(set(truth)):
        idx = [i for i, t in enumerate(truth) if t == s]
        recall[s] = float(np.mean([pred[i] == s for i in idx]))
    lenient = float(np.mean([p == t or (t == "tshirt" and p == "sweatshirt") for p, t in zip(pred, truth)]))
    conf = Counter(f"{t}→{p}" for p, t in zip(pred, truth) if p != t).most_common(8)
    return {"n": len(truth), "macro_recall": float(np.mean(list(recall.values()))),
            "acc": float(np.mean([p == t for p, t in zip(pred, truth)])), "acc_lenient_tshirt": lenient,
            "recall": recall, "errors": conf}


def main():
    _, categories, attr_cfg = tagging._load_configs()
    model, _ = tagging.load_tagger()
    scale = float(model.logit_scale.detach().exp())
    sub_cfg = attr_cfg["subcategory"]
    skip = set(sub_cfg.get("ai_skip", ()))
    subs = [s for s in categories["top"] if s not in skip]
    now = {s: sub_cfg["prompts"].get(s) or [f"a photo of a {s}"] for s in subs}
    data = {n: items(n) for n in (TUNE, CHECK)}

    def feats_for(choice):
        return [tagging._text_feats(tuple(choice[s])) for s in subs]

    def run(choice, name):
        meta, emb = data[name]
        return evaluate(meta, emb, subs, feats_for(choice), scale)

    result = {"subs": subs, "now": {n: run(now, n) for n in data}}
    choice, best = dict(now), result["now"][TUNE]["macro_recall"]
    for rnd in range(2):
        improved = False
        for s in TUNED:
            cand = list(dict.fromkeys(now[s] + POOL[s]))
            for k in (1, 2):
                for combo in itertools.combinations(cand, k):
                    trial = {**choice, s: list(combo)}
                    score = run(trial, TUNE)["macro_recall"]
                    if score > best + 1e-9:
                        best, choice, improved = score, trial, True
        print(f"{rnd + 1}바퀴 다듬기 macro {best:.3f}", flush=True)
        if not improved:
            break
    result["chosen"] = {s: choice[s] for s in TUNED}
    result["tuned"] = {n: run(choice, n) for n in data}
    out = ROOT / "outputs/item_attributes/top_prompts.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for label in ("now", "tuned"):
        for n in data:
            r = result[label][n]
            print(f"[{label}] {n} n={r['n']} macro {r['macro_recall']:.3f} acc {r['acc']:.3f} "
                  f"(티셔츠→맨투맨 허용 {r['acc_lenient_tshirt']:.3f}) {json.dumps({k: round(v, 2) for k, v in r['recall'].items()})}")
            print("    ", r["errors"])
    print(json.dumps(result["chosen"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
