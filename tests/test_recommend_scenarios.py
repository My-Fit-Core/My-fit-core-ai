"""추천 시나리오 테스트 (T17).

docs/samples/recommend_scenarios.json의 4개 시나리오가 /v1/recommend, /v1/recommend/swap을
통과하는지 확인한다. 완료 기준: 정상/옷 적음/날씨 극단 3종 에러 없이 응답.
샘플 JSON은 PR #149, 엔드포인트 edge case 테스트는 test_recommend_endpoint.py(T15).
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
_SAMPLES = json.loads(
    (Path(__file__).resolve().parents[1] / "docs/samples/recommend_scenarios.json").read_text(encoding="utf-8")
)


def _recommend_body(key):
    s = _SAMPLES[key]["request"]
    return {
        "weather": s["weather"],
        "main_style_id": s["main_style_id"],
        "sub_style_ids": s.get("sub_style_ids", []),
        "wardrobe": s["wardrobe"],
    }


def test_scenario_normal():
    """① 정상 (봄날씨 18°C, 페미닌) — 3세트, reasons 없음."""
    res = client.post("/v1/recommend", json=_recommend_body("1_정상_봄날씨_페미닌"))
    assert res.status_code == 200
    body = res.json()
    assert len(body["sets"]) == 3
    assert body["reasons"] == []


def test_scenario_fewer_items():
    """② 옷 적음 (상의+하의 1벌씩) — fewer_than_requested."""
    res = client.post("/v1/recommend", json=_recommend_body("2_옷_적음"))
    assert res.status_code == 200
    assert "fewer_than_requested" in res.json()["reasons"]


def test_scenario_extreme_weather():
    """③ 날씨 극단 (−10°C 폭설) — 3세트, 모든 세트에 아우터 포함."""
    res = client.post("/v1/recommend", json=_recommend_body("3_날씨_극단_한겨울_폭설"))
    assert res.status_code == 200
    body = res.json()
    assert len(body["sets"]) == 3
    for s in body["sets"]:
        assert any(i in s["item_ids"] for i in ["out_001", "out_002"]), (
            f"아우터 없는 세트: {s['item_ids']}"
        )


def test_scenario_swap():
    """④ swap — 블라우스(top_002) 교체 후보 3개."""
    s = _SAMPLES["4_swap_상의교체"]["request"]
    req = {
        "weather": s["weather"],
        "main_style_id": s["main_style_id"],
        "sub_style_ids": s.get("sub_style_ids", []),
        "wardrobe": s["wardrobe"],
        "outfit_item_ids": s["outfit_item_ids"],
        "slot": s["slot"],
    }
    res = client.post("/v1/recommend/swap", json=req)
    assert res.status_code == 200
    assert len(res.json()["candidates"]) == 3
