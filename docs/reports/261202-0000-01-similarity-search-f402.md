# F-402 따라입기 유사도 검색 구현

- 일시: 2026-12-02
- 작성: Claude (HandoA01 요청)
- 관련 TODO: 이슈 #104
- 관련 기능 ID: F-402

## 요약

포스트 착장 아이템과 내 옷장을 매칭하는 유사도 검색 모듈(`recommend/similarity.py`)과
엔드포인트(`POST /v1/follow`)를 구현했다.
코사인 유사도만 쓰되 카테고리 필터를 선행해 범주가 다른 아이템끼리의 허위 매칭을 차단했다.

## 변경 내역

- `recommend/similarity.py` 신규: `match_outfit()` 함수, 매칭률 보정 로직
- `app/schemas.py`: `FollowOutfitRequest`, `FollowItemMatch`, `FollowOutfitResult` 추가
- `app/main.py`: `POST /v1/follow` 엔드포인트 추가
- `tests/test_similarity.py` 신규: 4개 케이스

## 결과·측정치

| 항목 | 값 |
| --- | --- |
| 테스트 | 4/4 통과 |
| 의존성 추가 | 없음 (순수 Python, math 모듈만) |
| 대상 임베딩 | 512차원 FashionCLIP (L2 정규화 가정) |

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
| --- | --- | --- |
| 카테고리 필터 선행 | 261125 피드백 "코사인 단독 불충분" — 같은 카테고리 안에서만 비교하면 범주 혼합 오류 제거 | cross-encoder: 추가 모델 필요, MVP 범위 초과 |
| 매칭률 선형 보정 `(cosine - 0.30) / 0.65` | FashionCLIP 임베딩 실용 범위(0.30~0.95)에서 0–100% 매핑 | 원시 `cosine * 100`: 50% 미만이 거의 없어 직관과 괴리 |
| embedding 없는 아이템 무시 | 임베딩 없으면 비교 불가. 호출자가 필터링 책임 | 오류 반환: API 복잡도 증가 |

## 후속 작업

- 보정 임계값(`_LOW=0.30`, `_HIGH=0.95`)은 실제 옷장 데이터로 재보정 필요 (02-specs.md §5 TBD 해결)
- 이슈 #145 (fashionSigLIP 도입) 시 임베딩 교체만 하면 이 모듈 로직 그대로 재사용 가능
- FED-005 연동: `rate == 0` 또는 `all(m.wardrobe_item_id is None)` → empty state
