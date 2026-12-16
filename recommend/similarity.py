"""F-402 따라입기 유사도 검색.

포스트 착장 아이템(임베딩+카테고리)과 내 옷장을 매칭해
1:1 대체 아이템과 전체 매칭률(0–100 %)을 반환한다.

알고리즘:
  카테고리 필터 → 코사인 유사도 → 슬롯별 최고 매칭 → 평균 매칭률

ponytail: cross-encoder 없음, 카테고리 필터 + 코사인 + 무늬 가산점.
  ceiling: 소재·핏 차이가 임베딩에만 묻혀 과대 추정될 수 있음 (이슈 #145).
  12/04: 임베딩을 fashionSigLIP으로 교체(태깅 설정 encoder: siglip), 무늬가 같으면 가산점(사용자: 따라입기에 무늬가 중요).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ponytail: 매칭률 보정 기준값. 실데이터 수집 후 조정 (02-specs.md §5 TBD 해결).
#   cosine ≤ _LOW → 0 %, cosine ≥ _HIGH → 100 %, 그 사이 선형 보간.
_LOW = 0.30
_HIGH = 0.95
# 두 옷의 무늬(pattern)를 둘 다 알고 같으면 코사인에 더한다. 고를 때와 similarity·매칭률 모두(사용자 12/06, 1을 넘지 않음) [숫자]
PATTERN_BONUS = 0.05


@dataclass
class MatchedItem:
    post_item_id: str
    wardrobe_item_id: str | None   # None = 같은 카테고리 옷이 옷장에 없음 (FED-005)
    similarity: float              # 0–1, wardrobe_item_id가 None이면 0.0


@dataclass
class MatchResult:
    matches: list[MatchedItem]
    rate: float  # 0–100, 0 = FED-005 empty state 트리거
    dim_mismatch_count: int = 0  # 같은 카테고리 옷이 있지만 임베딩 차원 불일치로 후보에서 제외된 슬롯 수


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):  # 다른 임베딩 모델(예: 512 vs 768)끼리는 비교하지 않는다
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def _to_rate(cosine: float) -> float:
    """코사인 유사도 → 0–100 % 선형 보정."""
    return min(max((cosine - _LOW) / (_HIGH - _LOW), 0.0), 1.0) * 100.0


def match_outfit(
    post_items: list[tuple[str, str, list[float]]],  # (item_id, category, embedding)
    wardrobe: list[tuple[str, str, list[float]]],     # (item_id, category, embedding)
    post_patterns: dict[str, str | None] | None = None,      # item_id → 무늬(없으면 무늬를 보지 않는다)
    wardrobe_patterns: dict[str, str | None] | None = None,
) -> MatchResult:
    """포스트 아이템별 최적 옷장 매칭을 구하고 전체 매칭률을 반환한다.

    post_items, wardrobe 항목은 (item_id, category, embedding) 튜플.
    임베딩이 없는 항목은 호출 전에 걸러야 한다.
    """
    post_patterns, wardrobe_patterns = post_patterns or {}, wardrobe_patterns or {}
    by_cat: dict[str, list[tuple[str, list[float]]]] = {}
    for item_id, cat, emb in wardrobe:
        by_cat.setdefault(cat, []).append((item_id, emb))

    def bonus(post_id: str, wid: str) -> float:
        p, w = post_patterns.get(post_id), wardrobe_patterns.get(wid)
        return PATTERN_BONUS if p and w and p == w else 0.0

    matches: list[MatchedItem] = []
    dim_mismatch_count = 0
    for post_id, cat, post_emb in post_items:
        in_cat = by_cat.get(cat, [])
        candidates = [(wid, emb) for wid, emb in in_cat if len(emb) == len(post_emb)]
        if not candidates:
            if in_cat:  # 카테고리 옷은 있지만 임베딩 모델이 달라 비교 불가 (512-dim FashionCLIP vs 768-dim SigLIP)
                dim_mismatch_count += 1
            matches.append(MatchedItem(post_id, None, 0.0))
            continue
        # 무늬가 같으면 가산점: 고를 때도, 보여 주는 similarity·매칭률에도 더한다(사용자 12/06)
        # 1로 자르기 전 값으로 골라, 1을 넘는 후보가 여럿이어도 더 비슷한 옷을 고른다
        best_id, best_sim = max(
            ((wid, _cosine(post_emb, wemb) + bonus(post_id, wid)) for wid, wemb in candidates),
            key=lambda x: x[1],
        )
        matches.append(MatchedItem(post_id, best_id, max(0.0, min(best_sim, 1.0))))

    if not matches:
        return MatchResult([], 0.0)

    rate = sum(_to_rate(m.similarity) for m in matches) / len(matches)
    return MatchResult(matches, round(rate, 1), dim_mismatch_count)


if __name__ == "__main__":
    _emb = lambda v: [v] * 4  # noqa: E731  # 테스트용 4차원 임베딩
    post = [("p1", "top", _emb(1.0)), ("p2", "bottom", _emb(0.8))]
    wardrobe = [
        ("w1", "top", _emb(0.9)),
        ("w2", "top", _emb(0.3)),
        ("w3", "bottom", _emb(0.7)),
    ]
    res = match_outfit(post, wardrobe)
    assert res.matches[0].wardrobe_item_id == "w1"   # top 중 가장 유사
    assert res.matches[1].wardrobe_item_id == "w3"   # bottom 유일
    assert 0 < res.rate <= 100
    print(f"rate={res.rate}%  matches={[(m.post_item_id, m.wardrobe_item_id, round(m.similarity, 3)) for m in res.matches]}")
    print("ok")
