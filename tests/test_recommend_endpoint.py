"""추천·swap 엔드포인트 HTTP 레이어 테스트 (T15).

scoring.py 순수 함수 테스트는 test_recommend.py에 있다.
여기서는 엔드포인트 경계(422, 날씨 결측 처리, 응답 시간)를 확인한다.
"""
import time

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

_TOP = {
    "item_id": "t1", "category": "top", "subcategory": "tshirt", "sleeve": "short",
    "style_scores": [{"style_id": 2, "score": 0.6}],
}
_TOP2 = {
    "item_id": "t2", "category": "top", "subcategory": "blouse", "sleeve": "long",
    "style_scores": [{"style_id": 3, "score": 0.7}],
}
_BOTTOM = {
    "item_id": "b1", "category": "bottom", "subcategory": "jeans",
    "style_scores": [{"style_id": 2, "score": 0.5}],
}
_OUTER = {
    "item_id": "o1", "category": "outerwear", "subcategory": "coat", "warmth": "warm",
    "style_scores": [{"style_id": 1, "score": 0.5}],
}

_WEATHER = {"temperature": 18, "precipitation_type": "none"}
_WEATHER_COLD = {"temperature": -10, "precipitation_type": "snow"}


def _req(wardrobe, weather=None):
    return {"weather": weather or _WEATHER, "main_style_id": 2, "sub_style_ids": [], "wardrobe": wardrobe}


def test_recommend_ok():
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM, _OUTER]))
    assert res.status_code == 200
    body = res.json()
    assert body["sets"]
    assert all("item_ids" in s and "score" in s for s in body["sets"])


def test_recommend_no_base_returns_422():
    """상의도 하의도 원피스도 없으면 추천 불가."""
    res = client.post("/v1/recommend", json=_req([_OUTER]))
    assert res.status_code == 422


def test_recommend_weather_missing_temp():
    """기온·체감온도가 모두 없어도 200 (weather_unavailable reason)."""
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM], weather={"precipitation_type": "none"}))
    assert res.status_code == 200
    assert "weather_unavailable" in res.json()["reasons"]


def test_recommend_fewer_than_requested():
    """옷이 적어 3세트를 못 만들면 fewer_than_requested."""
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM]))
    assert res.status_code == 200
    assert "fewer_than_requested" in res.json()["reasons"]


def test_recommend_cold_no_outer():
    """추운 날씨에 아우터가 없으면 no_outer_for_cold."""
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM], weather=_WEATHER_COLD))
    assert res.status_code == 200
    assert "no_outer_for_cold" in res.json()["reasons"]


def test_swap_ok():
    res = client.post(
        "/v1/recommend/swap",
        json={**_req([_TOP, _TOP2, _BOTTOM]), "outfit_item_ids": ["t1", "b1"], "slot": "top"},
    )
    assert res.status_code == 200
    assert res.json()["candidates"] == ["t2"]


def test_swap_no_candidates_returns_422():
    """교체 가능한 같은 슬롯 아이템이 없으면 422."""
    res = client.post(
        "/v1/recommend/swap",
        json={**_req([_TOP, _BOTTOM]), "outfit_item_ids": ["t1", "b1"], "slot": "top"},
    )
    assert res.status_code == 422


def test_recommend_response_time():
    """ML 모델 없이 1초 이하."""
    start = time.monotonic()
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM, _OUTER]))
    elapsed = time.monotonic() - start
    assert res.status_code == 200
    assert elapsed < 1.0, f"응답 {elapsed:.3f}s"


# ── 하루 추천 (/v1/recommend/daily, 12/02): 1차 규칙 → 2차 LLM 검수 ──
def _daily(wardrobe, style_ids=(1, 2), weather=None):
    return {"weather": weather or _WEATHER, "style_ids": list(style_ids), "wardrobe": wardrobe}


_DAILY_WARDROBE = [_TOP, _TOP2, _BOTTOM, _OUTER,
                   {"item_id": "b2", "category": "bottom", "subcategory": "slacks",
                    "style_scores": [{"style_id": 1, "score": 0.6}]}]


def test_daily_without_key_uses_rule_result(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    body = client.post("/v1/recommend/daily", json=_daily(_DAILY_WARDROBE)).json()
    assert body["review"] == "skipped" and body["llm_tokens"] is None
    assert [r["style_id"] for r in body["results"]] == [1, 2]
    assert all(1 <= len(r["sets"]) <= 3 for r in body["results"])


def test_daily_applies_llm_pick(monkeypatch):
    import recommend.review as rv

    def fake(prompt):
        # 첫 추구미의 2번째 후보를 1위로, 첫 후보는 뺀다
        return '{"drop": [1], "pick": {"minimal": [2]}}', {"totalTokenCount": 600}

    monkeypatch.setattr(rv, "gemini_call", fake)
    base = client.post("/v1/recommend/daily", json=_daily(_DAILY_WARDROBE, (1,))).json()
    assert base["review"] == "applied" and base["llm_tokens"] == 600
    monkeypatch.setattr(rv, "gemini_call", lambda p: (_ for _ in ()).throw(RuntimeError("429")))
    rule = client.post("/v1/recommend/daily", json=_daily(_DAILY_WARDROBE, (1,))).json()
    assert rule["review"] == "failed"
    assert base["results"][0]["sets"][0] == rule["results"][0]["sets"][1]
    assert rule["results"][0]["sets"][0] not in base["results"][0]["sets"]


def test_daily_no_base_returns_422():
    assert client.post("/v1/recommend/daily", json=_daily([_OUTER])).status_code == 422


def test_daily_styles_do_not_repeat_same_outfit(monkeypatch):
    """추구미끼리 같은 코디(상의·하의·원피스·아우터가 모두 같음)가 반복되지 않는다(12/03)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    wardrobe = [
        {"item_id": f"t{i}", "category": "top", "subcategory": "knit",
         "style_scores": [{"style_id": 1, "score": 0.5}, {"style_id": 2, "score": 0.5}]} for i in range(3)
    ] + [
        {"item_id": f"b{i}", "category": "bottom", "subcategory": "slacks",
         "style_scores": [{"style_id": 1, "score": 0.5}, {"style_id": 2, "score": 0.5}]} for i in range(3)
    ]
    body = client.post("/v1/recommend/daily", json=_daily(wardrobe, (1, 2))).json()
    core = [frozenset(i for i in s["item_ids"]) for r in body["results"] for s in r["sets"]]
    assert len(core) == len(set(core)) and len(core) >= 4


def test_daily_small_closet_repeats_instead_of_empty(monkeypatch):
    """옷장이 작으면 뒤 추구미를 비우지 않고 겹치는 코디로 채우고 repeated_across_styles를 붙인다(12/03)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    body = client.post("/v1/recommend/daily", json=_daily([_TOP, _BOTTOM], (1, 2))).json()
    second = body["results"][1]
    assert second["sets"] and "repeated_across_styles" in second["reasons"]
    assert "repeated_across_styles" not in body["results"][0]["reasons"]


def test_wardrobe_gaps_endpoint():
    body = client.post("/v1/wardrobe/gaps", json={"main_style_id": 6, "wardrobe": [_TOP, _BOTTOM]}).json()
    codes = [g["code"] for g in body["gaps"]]
    assert "few_items" in codes and "no_heavy_outer" in codes
    style_gap = next(g for g in body["gaps"] if g["code"] == "style_category_empty")
    assert style_gap["style_id"] == 6 and style_gap["suggest"]


def test_hat_old_and_new_format_both_accepted():
    """모자 대분류(12/06): 새 형식 hat/beanie, 예전 형식 accessory/hat, 소분류 모름(hat/None) 모두 받는다."""
    from app.main import _to_scoring_items
    from app.schemas import WardrobeItemInput

    items = _to_scoring_items([
        WardrobeItemInput(item_id="h1", category="hat", subcategory="beanie"),
        WardrobeItemInput(item_id="h2", category="accessory", subcategory="hat"),
        WardrobeItemInput(item_id="h3", category="hat"),
    ])
    assert [(i.category, i.subcategory) for i in items] == [("hat", "beanie"), ("hat", ""), ("hat", "")]
    res = client.post("/v1/recommend", json=_req([_TOP, _BOTTOM, {"item_id": "h3", "category": "hat"}]))
    assert res.status_code == 200 and "h3" in res.json()["sets"][0]["item_ids"]


def test_daily_sets_carry_slots_and_scores(monkeypatch):
    """하루 추천도 /v1/recommend와 같은 선택 필드를 준다. 백엔드가 설명 문구에 쓴다(12/16)."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    s = client.post("/v1/recommend/daily", json=_daily(_DAILY_WARDROBE, (1,))).json()["results"][0]["sets"][0]
    assert set(s["slots"].values()) == set(s["item_ids"])
    assert s["aesthetic_score"] is not None and s["weather_score"] is not None
