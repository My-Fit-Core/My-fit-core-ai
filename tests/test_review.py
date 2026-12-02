"""추천 2차 LLM 검수(recommend/review.py). LLM은 가짜 함수로 바꾼다."""

import json

from recommend.review import build_prompt, review
from recommend.scoring import Item, Outfit, Weather

W = Weather(temp_c=-10, precip_type="snow")
ITEMS = [
    Item("t1", "top", "tshirt", sleeve="short"),
    Item("t2", "top", "knit"),
    Item("b1", "bottom", "slacks"),
    Item("o1", "outerwear", "coat", warmth="warm"),
]


def _o(*ids):
    slots = {"t": "top", "b": "bottom", "o": "outerwear"}
    return Outfit({slots[i[0]]: i for i in ids}, 0.5, 0.5, 0.5, 3)


GROUPS = {"minimal": [_o("t1", "b1", "o1"), _o("t2", "b1", "o1")], "casual": [_o("t2", "b1")]}


def test_prompt_is_text_only_and_numbered():
    prompt, index = build_prompt(GROUPS, {i.id: i for i in ITEMS}, W, 3)
    assert "기온 -10°C, 눈" in prompt and "1: 티셔츠(반팔) + 슬랙스 + 코트(따뜻함)" in prompt
    assert [k for k, _ in index.values()] == ["minimal", "minimal", "casual"]


def test_llm_drop_and_pick_applied():
    answer = json.dumps({"drop": [1], "pick": {"minimal": [2], "casual": [3]}})
    out, reasons, _ = review(GROUPS, ITEMS, W, call=lambda p: (answer, {"totalTokenCount": 10}))
    assert out["minimal"] == [GROUPS["minimal"][1]] and out["casual"] == GROUPS["casual"]
    assert reasons == []


def test_pick_from_other_style_or_unknown_number_ignored_and_rest_filled():
    answer = json.dumps({"drop": [], "pick": {"minimal": [3, 99, 2]}})
    out, _, _ = review(GROUPS, ITEMS, W, call=lambda p: (answer, {}))
    assert out["minimal"] == [GROUPS["minimal"][1], GROUPS["minimal"][0]]


def test_fallback_on_error_or_bad_answer():
    def boom(p):
        raise RuntimeError("429")

    out, reasons, _ = review(GROUPS, ITEMS, W, call=boom)
    assert out == GROUPS and reasons == ["llm_review_failed"]
    out, reasons, _ = review(GROUPS, ITEMS, W, call=lambda p: ("그냥 다 좋아요", {}))
    assert out == GROUPS and reasons == ["llm_review_unreadable"]


def test_no_key_skips(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    out, reasons, _ = review(GROUPS, ITEMS, W)
    assert out == GROUPS and reasons == ["llm_review_skipped"]


def test_all_dropped_falls_back_to_rule_order():
    answer = json.dumps({"drop": [1, 2, 3], "pick": {}})
    out, reasons, _ = review(GROUPS, ITEMS, W, call=lambda p: (answer, {}))
    assert out == GROUPS and reasons == []
