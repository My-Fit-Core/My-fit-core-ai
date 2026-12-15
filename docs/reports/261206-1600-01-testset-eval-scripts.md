# 테스트셋 구축 및 평가 스크립트 실행 결과

- 일시: 2026-12-06 16:00
- 작성: HandoA01
- 관련 TODO: `docs/todo/`
- 관련 기능 ID: F-203 (태깅), F-302 (추천)

## 요약

추천 품질 평가(`eval_recommend.py`)는 9/9 케이스 100% 통과. 태깅 Flat Lay 평가(`eval_tagging_flatlay.py`)는 테스트셋 45장(hat 10, shoes 10, bag 16, accessory 9)을 구축했으나 로컬 RAM 부족으로 직접 실행 불가 — 서버 환경에서 `python scripts/eval_tagging_flatlay.py --dir ~/Desktop/"Flat Lay"` 명령으로 실행해야 한다.

## 변경 내역

- `scripts/eval_recommend.py` — F-302 추천 품질 케이스 9개 (날씨·추구미·이너 슬롯·비 오는 날 등), 사진 불필요 (PR #180)
- `scripts/eval_tagging_flatlay.py` — F-203 Flat Lay 태깅 대분류 정확도 측정, 폴더 이름이 ground truth (PR #180)
- `scripts/eval_tagging_flatlay.py` — hat→accessory aliases 제거 (PR #190, hat이 대분류로 승격됨)
- 테스트셋: `~/Desktop/Flat Lay/` (레포에 미포함, 로컬 보관)

## 결과·측정치

### F-302 추천 품질 (`eval_recommend.py`)

실행 환경: 로컬 (ML 모델 불필요, 규칙 기반)

| 케이스 | 조건 | 결과 |
|--------|------|------|
| 추운 날(5°C) — 아우터 필수 | 아우터 없는 세트 없음 | ✓ 1.00 |
| 더운 날(28°C) — 아우터 없는 세트 1위 | 아우터 없는 세트가 최고점 | ✓ 1.00 |
| casual 추구미 일치 | hoodie+jeans가 1위 | ✓ 1.00 |
| y2k_vintage(10°C) — 이너 슬롯 포함 | 이너 아이템 포함 | ✓ 1.00 |
| y2k_vintage 여름(30°C) — 이너 슬롯 없음 | 이너 없는 세트 | ✓ 1.00 |
| 비 오는 날 — suede boots 대신 sneakers 1위 | 비 감점 반영 | ✓ 0.87 |
| 12°C 반소매 차단 — knit이 1위 상의 | 소매 규칙 반영 | ✓ 0.81 |
| 원피스+하의 레이어드 세트 존재 | 원피스 레이어드 슬롯 | ✓ 1.00 |
| 옷 부족 — fewer_than_requested reason 포함 | reason 코드 | ✓ 1.00 |

**9/9 통과 (100%)**

### F-203 태깅 Flat Lay (`eval_tagging_flatlay.py`)

테스트셋 구성 (`~/Desktop/Flat Lay/`):

| 폴더(ground truth) | 이미지 수 | 비고 |
|-------------------|----------|------|
| hat | 10 | baseball_cap 5, bucket_hat 1, beanie 1, 혼합 3 |
| shoes | 10 | sneakers 2, flats 3, boots 1, 혼합 4 |
| bag | 16 | shoulder_bag 위주 |
| accessory | 9 | 스카프·벨트·귀걸이·반지 등. 가방류 포함 이미지 1개 있음 |

**실행 결과**: 로컬 RAM 부족(SigLIP+CLIP 모델 ~4GB 필요, 가용 ~65MB)으로 SIGKILL.
서버에서 실행 (2026-12-15):
```
python scripts/eval_tagging_flatlay.py --dir ~/Desktop/"Flat Lay"
```

**43/45 (95.6%)**

| 카테고리 | 정답 | 전체 |
|---------|------|------|
| bag | 16 | 16 |
| hat | 10 | 10 |
| shoes | 10 | 10 |
| accessory | 7 | 9 |

오분류 2건 (모두 accessory → bag):
- `Best Women's Shoulder Bags 2026 — Fashionable & Functional.jpeg` → shoulder_bag
- `Timeless Neutral Accessories Flat Lay.jpeg` → crossbody_bag

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
|------|------|----------------|
| 테스트셋 레포 미포함 | 외부 이미지 저작권, 용량 | labels.json만 포함하는 방법도 있으나 이미지 없이 재현 불가 |
| Flat Lay 폴더 이름 = ground truth | 별도 labels.json 불필요, 추가 시 폴더만 생성 | labels.json 방식은 관리 오버헤드 |
| hat aliases 제거 (PR #190) | PR #185로 hat이 대분류 승격 | 그대로 두면 hat 10장이 accessory로 오평가 |

## 후속 작업

- ~~서버에서 `eval_tagging_flatlay.py` 실행 후 카테고리별 정확도를 이 Report에 보완~~ (완료 2026-12-15)
- accessory 폴더 가방 이미지 1개 (`Best Women's Shoulder Bags 2026...`) 는 bag 폴더로 이동 고려
