"""옷장 빈틈 분석(recommend/gaps.py)."""

from recommend.gaps import analyze
from recommend.scoring import Item


def _codes(w, styles=("casual",)):
    return [x["code"] for x in analyze(w, list(styles))]


def test_empty_style_and_season_gaps():
    w = [Item("t1", "top", "tshirt", {"casual": 0.8}, sleeve="short"), Item("b1", "bottom", "jeans", {"casual": 0.7})]
    gaps = analyze(w, ["office_classic"])
    assert [x["code"] for x in gaps] == [
        "few_items", "few_items", "no_heavy_outer", "no_long_sleeve", "style_category_empty", "style_category_empty"]
    few_bottom = gaps[1]
    assert few_bottom["category"] == "bottom" and (few_bottom["combos_now"], few_bottom["combos_after"]) == (1, 2)
    top_gap = gaps[4]
    assert top_gap["category"] == "top" and top_gap["suggest"] == ["shirt", "blouse"]


def test_no_base():
    assert _codes([Item("o1", "outerwear", "coat")])[0] == "no_base"
    assert "no_base" not in _codes([Item("d1", "dress", "long_dress")])


def test_full_wardrobe_has_no_gaps():
    s = {"casual": 0.8}
    w = [Item(f"t{i}", "top", "knit", s) for i in range(3)] + [Item(f"b{i}", "bottom", "jeans", s) for i in range(2)]
    w.append(Item("o1", "outerwear", "padding", s))
    assert _codes(w) == []


def test_unknown_sleeve_counts_as_possible_long_and_inner_ignored():
    w = [Item("t1", "top", "tshirt"), Item("i1", "top", "inner_tshirt", sleeve="long")]
    assert "no_long_sleeve" not in _codes(w)
    w = [Item("t1", "top", "tshirt", sleeve="short"), Item("i1", "top", "inner_tshirt", sleeve="long")]
    assert "no_long_sleeve" in _codes(w)


def test_few_items_only_when_combos_grow():
    assert "few_items" not in _codes([Item("d1", "dress", "long_dress")])
    gaps = analyze([Item("t1", "top", "knit"), Item("t2", "top", "knit")], ["casual"])
    few = [g for g in gaps if g["code"] == "few_items"]
    assert [g["category"] for g in few] == ["bottom"] and (few[0]["combos_now"], few[0]["combos_after"]) == (0, 2)
