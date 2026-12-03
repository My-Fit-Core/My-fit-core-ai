"""F-302 추천 품질 평가 — 고정 케이스.

사진 불필요. 케이스마다 옷장 + 날씨 + 기대 조건을 정의하고
추천 결과가 조건을 만족하는지 확인한다.

추구미 일치율: 1위 세트 평균 추구미 점수 / 옷장 최대 평균 점수.
(완전 일치 = 1.0, 낮을수록 추구미와 맞지 않는 옷이 추천됨)

    python scripts/eval_recommend.py
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recommend.scoring import Item, Recommendation, Weather, recommend

# ── 케이스 정의 ──────────────────────────────────────────────────────


@dataclass
class Case:
    name: str
    label: str
    wardrobe: list[Item]
    weather: Weather
    aesthetic: str
    check: Callable[[Recommendation], bool]


CASES: list[Case] = [
    Case(
        name="cold_requires_outer",
        label="추운 날(5°C) — 아우터 필수",
        wardrobe=[
            Item("hoodie", "top", "hoodie", {"casual": 0.8}),
            Item("jeans", "bottom", "jeans", {"casual": 0.7}),
            Item("coat", "outerwear", "coat", {"casual": 0.6}),
        ],
        weather=Weather(temp_c=5),
        aesthetic="casual",
        check=lambda res: bool(res.outfits) and all("outerwear" in o.items for o in res.outfits),
    ),
    Case(
        name="hot_no_outer",
        label="더운 날(28°C) — 아우터 없는 세트 1위",
        wardrobe=[
            Item("tshirt", "top", "tshirt", {"casual": 0.7}),
            Item("jeans", "bottom", "jeans", {"casual": 0.7}),
            Item("coat", "outerwear", "coat", {"casual": 0.6}),
        ],
        weather=Weather(temp_c=28),
        aesthetic="casual",
        check=lambda res: bool(res.outfits) and "outerwear" not in res.outfits[0].items,
    ),
    Case(
        name="aesthetic_alignment",
        label="casual 추구미 일치 — hoodie+jeans가 1위",
        wardrobe=[
            Item("hoodie", "top", "hoodie", {"casual": 0.9}),
            Item("tshirt", "top", "tshirt", {"casual": 0.3}),
            Item("jeans", "bottom", "jeans", {"casual": 0.8}),
            Item("slacks", "bottom", "slacks", {"casual": 0.2}),
        ],
        weather=Weather(temp_c=18),
        aesthetic="casual",
        check=lambda res: (
            bool(res.outfits)
            and res.outfits[0].items.get("top") == "hoodie"
            and res.outfits[0].items.get("bottom") == "jeans"
        ),
    ),
    Case(
        name="y2k_vintage_inner",
        label="y2k_vintage(10°C) — 이너 슬롯 포함",
        wardrobe=[
            Item("hoodie", "top", "hoodie", {"y2k_vintage": 0.8}),
            Item("inner", "top", "inner_tshirt", {"y2k_vintage": 0.6}),
            Item("jeans", "bottom", "jeans", {"y2k_vintage": 0.7}),
        ],
        weather=Weather(temp_c=10),
        aesthetic="y2k_vintage",
        check=lambda res: any("inner_top" in o.items for o in res.outfits),
    ),
    Case(
        name="no_inner_in_summer",
        label="y2k_vintage 여름(30°C) — 이너 슬롯 없음",
        wardrobe=[
            Item("hoodie", "top", "hoodie", {"y2k_vintage": 0.8}),
            Item("inner", "top", "inner_tshirt", {"y2k_vintage": 0.6}),
            Item("jeans", "bottom", "jeans", {"y2k_vintage": 0.7}),
        ],
        weather=Weather(temp_c=30),
        aesthetic="y2k_vintage",
        check=lambda res: all("inner_top" not in o.items for o in res.outfits),
    ),
    Case(
        name="rain_suede_penalty",
        label="비 오는 날 — suede boots 대신 sneakers 1위",
        wardrobe=[
            Item("knit", "top", "knit", {"casual": 0.7}),
            Item("jeans", "bottom", "jeans", {"casual": 0.7}),
            Item("suede_boots", "shoes", "boots", {"casual": 0.9}, material="suede"),
            Item("sneakers", "shoes", "sneakers", {"casual": 0.6}),
        ],
        weather=Weather(temp_c=15, precip_type="rain"),
        aesthetic="casual",
        check=lambda res: bool(res.outfits) and res.outfits[0].items.get("shoes") == "sneakers",
    ),
    Case(
        name="short_sleeve_cold_blocked",
        label="12°C 반소매 차단 — knit이 1위 상의",
        wardrobe=[
            Item("tshirt_s", "top", "tshirt", {"casual": 0.9}, sleeve="short"),
            Item("knit", "top", "knit", {"casual": 0.6}),
            Item("jeans", "bottom", "jeans", {"casual": 0.7}),
        ],
        weather=Weather(temp_c=12),
        aesthetic="casual",
        check=lambda res: bool(res.outfits) and res.outfits[0].items.get("top") != "tshirt_s",
    ),
    Case(
        name="dress_bottom_layer",
        label="원피스+하의 레이어드 세트 존재",
        wardrobe=[
            Item("dress", "dress", "long_dress", {"feminine": 0.9}),
            Item("jeans", "bottom", "jeans", {"feminine": 0.5}),
            Item("slacks", "bottom", "slacks", {"feminine": 0.3}),
        ],
        weather=Weather(temp_c=15),
        aesthetic="feminine",
        check=lambda res: any("dress" in o.items and "bottom" in o.items for o in res.outfits),
    ),
    Case(
        name="fewer_than_requested",
        label="옷 부족 — fewer_than_requested reason 포함",
        wardrobe=[
            Item("tshirt", "top", "tshirt", {"casual": 0.7}),
            Item("jeans", "bottom", "jeans", {"casual": 0.7}),
        ],
        weather=Weather(temp_c=20),
        aesthetic="casual",
        check=lambda res: "fewer_than_requested" in res.reasons,
    ),
]


# ── 추구미 일치율 ────────────────────────────────────────────────────


def _aesthetic_match_rate(res: Recommendation, wardrobe: list[Item], aesthetic: str) -> float | None:
    """1위 세트 평균 추구미 점수 / 옷장 내 최고 점수 아이템들의 평균.

    1.0에 가까울수록 추구미 점수가 높은 아이템이 추천됨.
    """
    if not res.outfits:
        return None
    top_outfit = res.outfits[0]
    item_map = {i.id: i for i in wardrobe}

    def score(item_id: str) -> float:
        item = item_map.get(item_id)
        if item and item.aesthetic_scores:
            return item.aesthetic_scores.get(aesthetic, 0.0)
        return 0.0

    outfit_scores = [score(iid) for iid in top_outfit.items.values()]
    if not outfit_scores:
        return None
    outfit_avg = sum(outfit_scores) / len(outfit_scores)

    # 같은 슬롯 조합에서 가능한 최고 평균 (단순 슬롯별 최고 합산)
    slots = set(top_outfit.items.keys())
    slot_bests = []
    for slot in slots:
        candidates = [i for i in wardrobe if _slot_of(i) == slot and i.aesthetic_scores]
        if candidates:
            slot_bests.append(max(i.aesthetic_scores.get(aesthetic, 0.0) for i in candidates))
    if not slot_bests:
        return None
    best_avg = sum(slot_bests) / len(slot_bests)
    return outfit_avg / best_avg if best_avg > 0 else None


def _slot_of(item: Item) -> str:
    from recommend.scoring import CONFIG
    if item.subcategory in CONFIG.get("layered", {}).get("inner_subcategories", []):
        return "inner_top"
    return item.category


# ── 실행 ─────────────────────────────────────────────────────────────


def main() -> None:
    passed = 0
    print("F-302 추천 품질 평가\n")
    for case in CASES:
        res = recommend(case.wardrobe, case.weather, case.aesthetic)
        ok = case.check(res)
        rate = _aesthetic_match_rate(res, case.wardrobe, case.aesthetic)
        passed += ok
        mark = "✓" if ok else "✗"
        rate_str = f"  일치율={rate:.2f}" if rate is not None else ""
        print(f"  {mark} {case.label}{rate_str}")
        if not ok and res.outfits:
            print(f"      → 1위 세트: {res.outfits[0].items}  reasons={res.reasons}")
        elif not ok:
            print(f"      → 결과 없음  reasons={res.reasons}")

    total = len(CASES)
    print(f"\n결과: {passed}/{total} 통과 ({passed / total * 100:.0f}%)")


if __name__ == "__main__":
    main()
