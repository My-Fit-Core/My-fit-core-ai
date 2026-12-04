"""옷장 빈틈 분석 (12/03 사용자 요청). 모델·LLM 없이 개수와 추천 규칙으로 "무엇이 없어서 추천이 막히는지"를 찾는다.

빈틈 코드(code) — 화면 문구는 프론트가 정한다. message는 참고용 한국어
- no_base: 상의+하의 또는 원피스가 없어 코디를 만들 수 없음
- few_items: 상의·하의가 min_count보다 적음. combos_now → combos_after(그 대분류 1벌 추가 시 상의×하의 + 원피스 조합 수)
- no_heavy_outer: 코트·패딩이 없음(cold_rules 기준 이하로 추우면 아우터 조건을 못 채움)
- no_long_sleeve: 긴팔 상의·원피스가 없음(cold_rules 반팔 기준보다 추우면 상의 조건을 못 채움). 소매를 모르는 옷은 긴팔일 수 있어 센다
- style_category_empty: 추구미 점수가 style_score_min 이상인 옷이 상의 또는 하의에 하나도 없음 → 대표 아이템 중 없는 것 추천
"""

from __future__ import annotations

from recommend.review import STYLE_KO, SUB_KO
from recommend.scoring import CONFIG, Item

CORE = ("top", "bottom")


def _combos(n_top: int, n_bottom: int, n_dress: int) -> int:
    return n_top * n_bottom + n_dress


def analyze(wardrobe: list[Item], style_keys: list[str], cfg: dict | None = None) -> list[dict]:
    cfg = cfg or CONFIG
    g, cold = cfg["gaps"], cfg["cold_rules"]
    inner = set(cfg.get("layered", {}).get("inner_subcategories", []))
    by_cat: dict[str, list[Item]] = {}
    for i in wardrobe:
        by_cat.setdefault(i.category, []).append(i)
    tops = [i for i in by_cat.get("top", []) if i.subcategory not in inner]
    n = {"top": len(tops), "bottom": len(by_cat.get("bottom", [])), "dress": len(by_cat.get("dress", []))}
    out: list[dict] = []

    if not (n["top"] and n["bottom"]) and not n["dress"]:
        need = [c for c in CORE if not n[c]]
        out.append({"code": "no_base", "categories": need,
                    "message": f"{'·'.join({'top': '상의', 'bottom': '하의'}[c] for c in need)}가 없어 코디를 만들 수 없어요"})

    now = _combos(n["top"], n["bottom"], n["dress"])
    for cat, ko in (("top", "상의"), ("bottom", "하의")):
        after = _combos(n["top"] + (cat == "top"), n["bottom"] + (cat == "bottom"), n["dress"])
        if n[cat] < g["min_count"][cat] and after > now:  # 상대편이 0벌이면 1벌 더해도 늘지 않는다(no_base가 알린다)
            out.append({"code": "few_items", "category": cat, "count": n[cat], "combos_now": now, "combos_after": after,
                        "message": f"{ko}를 한 벌 더 등록하면 코디가 {now}개에서 {after}개로 늘어요"})

    outers = {i.subcategory for i in by_cat.get(cfg["outer_slot"], [])}
    heavy = min(cold["outer"], key=lambda o: o["below_c"])  # 가장 추운 줄(코트·패딩)
    if not outers & set(heavy["allowed"]):
        out.append({"code": "no_heavy_outer", "below_c": heavy["below_c"], "suggest": heavy["allowed"],
                    "message": f"코트·패딩이 없어서 {heavy['below_c']}°C 아래로 추워지면 추천을 만들기 어려워요"})

    sleeveless = set(cold["sleeveless_subcategories"])
    long_ok = [i for i in [*tops, *by_cat.get("dress", [])] if i.sleeve != "short" and i.subcategory not in sleeveless]
    if tops and not long_ok:
        out.append({"code": "no_long_sleeve", "below_c": cold["short_sleeve_below_c"],
                    "message": f"긴팔 상의가 없어서 {cold['short_sleeve_below_c']}°C 아래로 내려가면 추천을 만들기 어려워요"})

    have_subs = {i.subcategory for i in wardrobe}
    for key in style_keys:
        key_items = g["style_key_items"].get(key, [])
        for cat in CORE:
            items = tops if cat == "top" else by_cat.get(cat, [])
            if any((i.aesthetic_scores or {}).get(key, 0) >= g["style_score_min"] for i in items):
                continue
            cat_subs = set(cfg["categories"][cat])
            suggest = [s for s in key_items if s in cat_subs and s not in have_subs]
            if suggest:
                out.append({"code": "style_category_empty", "style": key, "category": cat, "suggest": suggest,
                            "message": f"{STYLE_KO.get(key, key)} 느낌의 {'상의' if cat == 'top' else '하의'}가 없어요. "
                                       f"{', '.join(SUB_KO.get(s, s) for s in suggest)} 같은 옷이 있으면 좋아요"})
    return out

