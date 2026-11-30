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
