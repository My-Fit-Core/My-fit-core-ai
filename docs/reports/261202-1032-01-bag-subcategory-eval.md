# 가방 소분류 4종 vs 8종 정확도 비교 평가

- 일시: 2026-12-02 10:32
- 작성: HandoA01 (Claude Code)
- 관련 TODO: `docs/todo/category-taxonomy.md`
- 관련 기능 ID: F-203, 이슈 #132

## 요약

가방 소분류를 현행 4종(`shoulder_bag`, `tote_bag`, `backpack`, `crossbody_bag`)에서 회의 제안 8종으로 확장했을 때 FashionCLIP zero-shot 태깅 정확도가 어떻게 변하는지 이미지 16장으로 평가했다. 3장(19%)에서 분류가 바뀌었고, 이 중 개선 1건·악화 2건으로 집계됐다. **4종 유지를 결정한다.**

## 변경 내역

- `scripts/eval_bag_subcategory.py` 추가 — 4종·8종 나란히 비교하는 로컬 평가 스크립트

## 결과·측정치

**테스트 조건**
- 모델: `patrickjohncyh/fashion-clip` (ViT-B/32)
- 이미지: 바탕화면 `bag/` 폴더 16장 (흰 배경 상품 사진 및 착장/생활 사진 혼합)
- 평가 방식: 정답 라벨 없음 — 이미지 직접 육안 확인으로 오분류 여부 판정

**4종 집계**

| 소분류 | 장수 |
|--------|------|
| shoulder_bag | 11 |
| backpack | 3 |
| crossbody_bag | 1 |
| tote_bag | 1 |

**4종 → 8종 변경된 케이스 (3/16장)**

| 파일 | 4종 판정 | 8종 판정 | 실제 | 평가 |
|------|----------|----------|------|------|
| 12.jpeg | crossbody_bag (36%) | bucket_bag (67%) | bucket_bag (drawstring) | ✅ 개선 |
| 3.jpeg | shoulder_bag (74%) | mini_bag (75%) | shoulder_bag (어깨끈 있는 중형) | ❌ 악화 |
| 14.jpeg | shoulder_bag (75%) | mini_bag (84%) | clutch (손잡이·끈 없는 파우치) | ❌ 악화 (clutch가 선택지임에도 mini_bag 선택) |

**Confidence 변화 (전체 평균)**
- shoulder_bag 1위 케이스 11장 평균: 85% → 74% (−11%p)
- 가장 큰 하락: 2.jpeg 92% → 50%

**신규 소분류 쏠림 현상**
- 8종 환경에서 mini_bag: 2장, bucket_bag: 1장 선택
- mini_bag 선택된 2장 중 1장(3번)은 실제 shoulder_bag → 오분류
- clutch가 선택지임에도 14번이 mini_bag으로 쏠림 → 프롬프트 없이 이름만으론 clutch 판별 불가

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
|------|------|-----------------|
| 가방 소분류 **4종 유지** | 8종 전환 시 개선 1건 vs 악화 2건. shoulder_bag → mini_bag 오분류가 신규 발생. clutch가 존재해도 mini_bag으로 쏠림. 전반적 confidence 11%p 하락. 가은씨 "소분류 늘면 AI가 헷갈림" 우려가 이번 테스트에서 실증됨 | 8종 전환: 버킷백·클러치 판별이 추구미 보너스에 유리하지만 프롬프트 없이 이름만으로는 오분류가 더 늘어남 |
| 8종 확장의 **선행 조건 명시** | 각 신규 소분류에 형태·재질·특징을 담은 판정 문장(prompts) 작성 후 재평가 | 프롬프트 없이 카테고리 수만 늘리면 기존 소분류 confidence가 희석됨 |

## 후속 작업

- [ ] 8종으로 재도전할 경우: `configs/attributes.yaml`의 `subcategory.prompts`에 `mini_bag`, `bucket_bag`, `waist_bag`, `clutch` 판정 문장 추가 후 동일 이미지로 재평가
- [ ] 테스트 이미지 라벨링: 정답 라벨이 없어 육안 판정에 의존했음. 소분류별 10장 이상 라벨 데이터 확보하면 정량 평가 가능
