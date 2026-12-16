from recommend.similarity import MatchedItem, match_outfit

_E = lambda v: [v] * 8  # noqa: E731  # 테스트용 균일 벡터


def test_same_category_matches_best():
    post = [("p_top", "top", _E(1.0))]
    wardrobe = [("w1", "top", _E(0.9)), ("w2", "top", _E(0.5)), ("w3", "bottom", _E(0.99))]
    res = match_outfit(post, wardrobe)
    # 같은 카테고리(top)에서 선택, bottom은 무시
    assert res.matches[0].wardrobe_item_id == "w1"
    assert 0 < res.rate <= 100


def test_no_category_match_returns_none():
    post = [("p", "shoes", _E(1.0))]
    wardrobe = [("w", "top", _E(1.0))]
    res = match_outfit(post, wardrobe)
    assert res.matches[0].wardrobe_item_id is None
    assert res.matches[0].similarity == 0.0
    assert res.rate == 0.0


def test_empty_post_items():
    res = match_outfit([], [("w", "top", _E(1.0))])
    assert res.matches == []
    assert res.rate == 0.0


def test_multiple_slots_rate_averaged():
    post = [("p1", "top", _E(1.0)), ("p2", "bottom", _E(1.0))]
    wardrobe = [("w1", "top", _E(1.0)), ("w2", "bottom", _E(1.0))]
    res = match_outfit(post, wardrobe)
    assert len(res.matches) == 2
    assert all(m.wardrobe_item_id is not None for m in res.matches)
    assert res.rate == 100.0


def test_same_pattern_breaks_near_tie():
    """임베딩이 거의 같으면 무늬가 같은 옷을 고른다(12/04). 무늬를 모르면 가산점 없음."""
    from recommend.similarity import match_outfit

    post = [("p1", "top", [1.0, 0.0])]
    wardrobe = [("w_solid", "top", [0.99, 0.141]), ("w_check", "top", [0.98, 0.199])]
    assert match_outfit(post, wardrobe).matches[0].wardrobe_item_id == "w_solid"
    res = match_outfit(post, wardrobe, {"p1": "check"}, {"w_solid": "solid", "w_check": "check"})
    assert res.matches[0].wardrobe_item_id == "w_check"
    assert abs(res.matches[0].similarity - 1.0) < 1e-3  # 0.98 + 0.05, 1을 넘지 않음


def test_different_embedding_dims_not_compared():
    from recommend.similarity import match_outfit

    res = match_outfit([("p1", "top", [1.0] * 4)], [("w1", "top", [1.0] * 3)], {"p1": "check"}, {"w1": "check"})
    assert res.matches[0].wardrobe_item_id is None
    assert res.matches[0].similarity == 0.0
    assert res.dim_mismatch_count == 1  # 카테고리는 같지만 FashionCLIP(512) vs SigLIP(768) 차원 불일치


def test_dim_mismatch_vs_no_category():
    """차원 불일치(dim_mismatch_count↑)와 카테고리 없음(dim_mismatch_count 0)을 구분한다."""
    from recommend.similarity import match_outfit

    # bottom 옷이 옷장에 아예 없는 경우
    res_no_cat = match_outfit([("p1", "bottom", [1.0] * 8)], [("w1", "top", [1.0] * 8)])
    assert res_no_cat.dim_mismatch_count == 0

    # bottom 옷이 있지만 차원이 다른 경우 (SigLIP vs FashionCLIP)
    res_mismatch = match_outfit([("p1", "bottom", [1.0] * 768)], [("w1", "bottom", [1.0] * 512)])
    assert res_mismatch.dim_mismatch_count == 1
    assert res_mismatch.matches[0].wardrobe_item_id is None


def test_pattern_bonus_over_one_still_picks_closer():
    """가산점으로 둘 다 1을 넘어도 코사인이 더 큰 옷을 고른다."""
    from recommend.similarity import match_outfit

    post = [("p1", "top", [1.0, 0.0])]
    wardrobe = [("w_96", "top", [0.96, 0.28]), ("w_99", "top", [0.99, 0.141])]
    res = match_outfit(post, wardrobe, {"p1": "check"}, {"w_96": "check", "w_99": "check"})
    assert res.matches[0].wardrobe_item_id == "w_99" and res.matches[0].similarity == 1.0
