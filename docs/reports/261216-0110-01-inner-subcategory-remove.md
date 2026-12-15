# 이너 소분류 2종을 AI 분류표에서 뺌

- 일시: 2026-12-16 01:10
- 작성: AI 파트 (Claude Code)
- 관련 TODO: `docs/todo/inner-tshirt-subcategory.md`, `docs/todo/category-taxonomy.md`
- 관련 기능 ID: F-203 (태깅), #115 (추천 이너 슬롯)

## 요약

`inner_tshirt`, `sleeveless_inner`를 AI 분류표에서 뺐다(사용자 결정 12/16). 백엔드·프론트 분류표에는 이 두 종이 없어서, AI가 이너로 판정한 옷은 "세부 분류 미확정"으로 저장되고 추천에서도 빠지고 있었다(`261215-2257-01-site-qa.md`). 이제 AI는 이런 옷을 다른 상의 소분류 중에서 고른다.

## 변경 내역

- `configs/categories.yaml`: top 소분류에서 이너 2종 삭제
- `configs/attributes.yaml`: 이너 판정 문장 삭제, `ai_skip`을 비움
- `configs/recommend.yaml`: 따뜻함 표·소매 목록·민소매 목록에서 이너 삭제. `layered.inner_subcategories`는 남기고 지금은 쓰이지 않는다고 주석을 달았다
- `tests/test_recommend.py`, `tests/test_recommend_style_mix.py`: 레이어드 테스트가 이너를 넣은 설정(`LAYER_CFG`)으로 돌게 바꿈

## 결과·측정치

- 전체 테스트: 279 passed, 2 skipped.
- 사이트 동작은 그대로다. 백엔드에 이너가 없어 지금도 이너 옷은 소분류 null로 들어오고 레이어드 슬롯은 채워지지 않았다.

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
| --- | --- | --- |
| 레이어드 슬롯 코드는 남긴다 | 시연 전이라 변경을 줄이고, 이너를 다시 넣으면 바로 쓸 수 있다(사용자 12/16) | 레이어드 기능 삭제: 12/11 결정(Y2K/빈티지·보헤미안에 레이어드)을 되돌리게 된다 |

## 후속 작업

- 레이어드를 다시 쓰려면 이너 소분류를 백엔드·프론트·AI 분류표에 함께 넣어야 한다.
