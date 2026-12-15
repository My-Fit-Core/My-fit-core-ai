"""메인·보조 추구미 섞기, 레이어드 키, 추천 응답의 선택 필드 (#106).

scoring 순수 함수와 /v1/recommend 경계를 같이 확인한다.
"""

import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app
from recommend.scoring import (
    CONFIG,
    ROOT,
    Item,
    Weather,
    recommend,
    style_weights,
    swap,
)
from tests.test_recommend import LAYER_CFG

MILD = Weather(temp_c=20, precip_type="none", humidity=50, wind_ms=2, precip_prob=10)
STYLE_KEYS = set(
    yaml.safe_load((ROOT / "configs/style_ids.yaml").read_text(encoding="utf-8"))[
        "styles"
    ].values()
)


# ── A1. 메인·보조 추구미 섞기 ──


def test_style_weights_main_only_is_one():
    assert style_weights("feminine", [], CONFIG) == {"feminine": 1.0}
    # 메인과 같은 보조는 없는 것과 같다
    assert style_weights("feminine", ["feminine"], CONFIG) == {"feminine": 1.0}


def test_style_weights_subs_share_and_sum_to_one():
    mix = CONFIG["style_mix"]
    w = style_weights("feminine", ["minimal", "casual", "minimal"], CONFIG)
    assert w == pytest.approx(
        {"feminine": mix["main"], "minimal": mix["subs"] / 2, "casual": mix["subs"] / 2}
    )
    assert sum(w.values()) == pytest.approx(1.0)


def test_style_mix_weights_sum_to_one():
    mix = CONFIG["style_mix"]
    assert mix["main"] + mix["subs"] == pytest.approx(1.0)


def _two_tops():
    return [
        Item("t_fem", "top", "blouse", {"feminine": 0.6, "minimal": 0.0}),
        Item("t_min", "top", "knit", {"feminine": 0.4, "minimal": 0.9}),
        Item("b", "bottom", "slacks", {"feminine": 0.5, "minimal": 0.5}),
    ]


def test_sub_style_changes_top_pick():
    # 메인만: 페미닌 0.6 > 0.4
    assert recommend(_two_tops(), MILD, "feminine").outfits[0].items["top"] == "t_fem"
    # 보조 미니멀: 0.7*0.6 + 0.3*0.0 = 0.42 < 0.7*0.4 + 0.3*0.9 = 0.55
    rec = recommend(_two_tops(), MILD, "feminine", sub_aesthetic_keys=["minimal"])
    assert rec.outfits[0].items["top"] == "t_min"


def test_no_subs_matches_single_key_call():
    """보조가 없으면 지금(메인 키 하나)과 점수가 같다."""
    a = recommend(_two_tops(), MILD, "feminine")
    b = recommend(_two_tops(), MILD, "feminine", sub_aesthetic_keys=[])
    assert [(o.items, o.score) for o in a.outfits] == [
        (o.items, o.score) for o in b.outfits
    ]


def test_item_without_sub_score_counts_zero():
    item = Item("t", "top", "blouse", {"feminine": 1.0})
    rec = recommend(
        [item, Item("b", "bottom", "slacks", {"feminine": 1.0})],
        MILD,
        "feminine",
        sub_aesthetic_keys=["minimal"],
    )
    assert rec.outfits[0].aesthetic_score == pytest.approx(CONFIG["style_mix"]["main"])


def test_swap_uses_sub_styles():
    wardrobe = [*_two_tops(), Item("t_other", "top", "tshirt", {"feminine": 0.1})]
    only_main = swap(wardrobe, MILD, "feminine", ["t_other", "b"], "top")
    assert [c.item_id for c in only_main.candidates] == ["t_fem", "t_min"]
    mixed = swap(
        wardrobe,
        MILD,
        "feminine",
        ["t_other", "b"],
        "top",
        sub_aesthetic_keys=["minimal"],
    )
    assert [c.item_id for c in mixed.candidates] == ["t_min", "t_fem"]


# ── A2. 레이어드 키 ──


def test_layered_keys_are_known_styles():
    """layered.aesthetic_keys가 7종 키(style_ids.yaml)에 없으면 API로는 레이어드가 켜지지 않는다."""
    keys = set(CONFIG["layered"]["aesthetic_keys"])
    assert keys and keys <= STYLE_KEYS, keys - STYLE_KEYS


def _layer_wardrobe():
    return [
        Item("t_hood", "top", "hoodie", {"casual": 0.7, "bohemian": 0.5}),
        Item("t_inner", "top", "inner_tshirt", {"casual": 0.5, "bohemian": 0.6}),
        Item("b_jeans", "bottom", "jeans", {"casual": 0.5}),
    ]


def test_layered_on_for_each_layered_key():
    for key in CONFIG["layered"]["aesthetic_keys"]:
        rec = recommend(_layer_wardrobe(), Weather(temp_c=10), key, config=LAYER_CFG)
        assert any("inner_top" in o.items for o in rec.outfits), key


def test_layered_on_by_sub_style_only_if_configured():
    layered_key = CONFIG["layered"]["aesthetic_keys"][0]
    rec = recommend(
        _layer_wardrobe(),
        Weather(temp_c=10),
        "casual",
        config=LAYER_CFG,
        sub_aesthetic_keys=[layered_key],
    )
    assert any("inner_top" in o.items for o in rec.outfits)

    cfg = {**LAYER_CFG, "layered": {**LAYER_CFG["layered"], "include_sub_styles": False}}
    rec = recommend(
        _layer_wardrobe(),
        Weather(temp_c=10),
        "casual",
        config=cfg,
        sub_aesthetic_keys=[layered_key],
    )
    assert all("inner_top" not in o.items for o in rec.outfits)


# ── A3. /v1/recommend 응답 선택 필드 ──

client = TestClient(app)


def _req(**kw):
    return {
        "weather": {"temperature": 18, "precipitation_type": "none"},
        "main_style_id": 3,
        "sub_style_ids": [1],
        "wardrobe": [
            {
                "item_id": "t1",
                "category": "top",
                "subcategory": "blouse",
                "sleeve": "long",
                "style_scores": [
                    {"style_id": 3, "score": 0.8},
                    {"style_id": 1, "score": 0.2},
                ],
            },
            {
                "item_id": "b1",
                "category": "bottom",
                "subcategory": "slacks",
                "style_scores": [{"style_id": 1, "score": 0.6}],
            },
            {
                "item_id": "s1",
                "category": "shoes",
                "subcategory": "sneakers",
                "style_scores": [],
            },
        ],
        **kw,
    }


def test_recommend_breakdown_fields():
    body = client.post("/v1/recommend", json=_req()).json()
    s = body["sets"][0]
    assert s["slots"] == {"top": "t1", "bottom": "b1", "shoes": "s1"}
    assert sorted(s["item_ids"]) == sorted(s["slots"].values())
    w = CONFIG["weights"]
    assert s["score"] == pytest.approx(
        w["aesthetic"] * s["aesthetic_score"] + w["weather"] * s["weather_score"]
    )
    # 옷 평균: (0.7*0.8 + 0.3*0.2 + 0.7*0 + 0.3*0.6) / 2 (신발은 점수 없음 → 빠짐)
    assert s["aesthetic_score"] == pytest.approx(
        (0.7 * 0.8 + 0.3 * 0.2 + 0.3 * 0.6) / 2
    )
    assert s["warmth"] == 3  # 긴팔 블라우스 2 + 슬랙스 1
    assert body["target_warmth"] == [2, 3]
    assert (
        "humidity" in body["missing_weather"]
        and "temperature" not in body["missing_weather"]
    )


def test_recommend_target_warmth_null_without_temperature():
    body = client.post(
        "/v1/recommend", json=_req(weather={"precipitation_type": "none"})
    ).json()
    assert body["target_warmth"] is None
    assert (
        "temperature" in body["missing_weather"]
        and "feels_like" in body["missing_weather"]
    )


def test_unknown_sub_style_id_is_ignored():
    a = client.post("/v1/recommend", json=_req(sub_style_ids=[])).json()
    b = client.post("/v1/recommend", json=_req(sub_style_ids=[99])).json()
    assert a["sets"] == b["sets"]


def test_swap_endpoint_uses_sub_styles():
    wardrobe = [
        {
            "item_id": "t_fem",
            "category": "top",
            "subcategory": "blouse",
            "style_scores": [{"style_id": 3, "score": 0.6}],
        },
        {
            "item_id": "t_min",
            "category": "top",
            "subcategory": "knit",
            "style_scores": [
                {"style_id": 3, "score": 0.4},
                {"style_id": 1, "score": 0.9},
            ],
        },
        {
            "item_id": "t_other",
            "category": "top",
            "subcategory": "tshirt",
            "style_scores": [{"style_id": 3, "score": 0.1}],
        },
        {
            "item_id": "b",
            "category": "bottom",
            "subcategory": "slacks",
            "style_scores": [],
        },
    ]
    req = {
        **_req(wardrobe=wardrobe),
        "outfit_item_ids": ["t_other", "b"],
        "slot": "top",
    }
    assert client.post("/v1/recommend/swap", json=req).json()["candidates"] == [
        "t_min",
        "t_fem",
    ]
    req["sub_style_ids"] = []
    assert client.post("/v1/recommend/swap", json=req).json()["candidates"] == [
        "t_fem",
        "t_min",
    ]
