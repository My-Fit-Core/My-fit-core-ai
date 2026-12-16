# 00. TODO 목록

> 작업을 시작하거나 끝낼 때 이 표의 상태를 갱신합니다. 상세 맥락은 각 파일에 있습니다.
> 상태: 대기 / 진행중 / 보류 / 완료

## P0 — MVP 블로커 (순서대로 처리)

| 상태 | 작업 | 이슈 | 관련 기능 | 파일 | 완료 Report |
| --- | --- | --- | --- | --- | --- |
| 완료 | 일일 추천과 따라입기 예시 검증 | #194 | F-402·일일 추천 | [작업](validated-integration-examples.md) | [시험 기록](../reports/261207-1028-01-validated-integration-examples.md) |
| 완료 | 레포 초기 세팅 | — | — | — | `261009-1840-01-repo-initial-setup.md` |
| 진행중 | 회의 확정 사항 정리 (추구미·카테고리·지연시간·추천 위치 등) | — | 전체 | `meeting-decisions-1013.md` | |
| 진행중 | 백엔드 API 계약 v1 — 스키마 v1 머지(#116), 백엔드 확인 대기 | #98 | F-201~203 | `api-contract-v1.md` | `261126-0230-01-api-schema-v1.md` |
| 진행중 | 카테고리 소분류 확정 및 categories.yaml 반영 (T2) — 12/06 모자 대분류 반영(`261206-1547-01-hat-category.md`), 이너·midi_skirt는 백엔드와 맞출 것. 12/15 QA에서 백엔드·프론트 미반영 확인. 12/16 모자 5종 확정·midi_dress 추가·cargo_pants 제외, 12/16 운영 DB 적용 후 백엔드 #68·프론트 #142·AI #237 배포 완료 | #97, #211 | F-203 | `category-taxonomy.md` | `261215-2257-01-site-qa.md`, `261216-1000-01-midi-dress.md` |
| 진행중 | Vision 파이프라인 PoC (검출+누끼+태깅) | — | F-201, F-202, F-203 | `vision-pipeline-poc.md` | |
| 진행중 | FashionCLIP 태깅 v1 머지(#118). 오프숄더 판정은 꺼 둠, 기준값 초안 | — | F-203 | `fashionclip-tagging.md` | `261126-0300-01-tagging-v1.md` |
| 진행중 | /v1/analyze 통합 엔드포인트 머지(#120). 실제 모델 자동 테스트는 T1 사진 후 | #101 | F-201~203 | `analyze-endpoint.md` | `261126-0330-01-analyze-pipeline.md` |
| 진행중 | 테스트셋·정확도 평가 — K-Fashion 옷 한 벌 측정 완료(#123), T1 사진 대기 | #99 | F-201~203, F-302, F-402 | `testset-and-eval.md` | `261126-0930-01-item-attribute-eval.md` |

## P0 — MVP 필수 (병렬 가능)

| 상태 | 작업 | 이슈 | 관련 기능 | 파일 | 완료 Report |
| --- | --- | --- | --- | --- | --- |
| 완료 | 추천 엔진 v0 — 엔드포인트·swap·시나리오 테스트 완료 (T15 PR#150, T17 PR#149) | — | F-302, F-304 | `recommend-engine-v0.md` | `261130-2217-01-recommend-scenarios-t17.md` |
| 대기 | 오프숄더 규칙 jacket 제외 — blazer만 never_with 유지 | #130 | F-302, F-304 | — | |
| 결정 대기 | 가방·모자·악세서리 소분류 확장 제안 검토 (HandoA01) | #132 | F-203, F-302 | `category-taxonomy.md` | `261127-0125-01-category-taxonomy-proposal.md` |
| 대기 | 잘린 옷 이미지 채우기(생성형 AI, 서빙 GPU) — 발표 이후 | — | F-202 | `garment-completion.md` | |
| 대기 | 추구미별 온보딩 이미지 선정 및 Y2K 데이터 소스 확보 | #100 | F-201, F-203, F-302 | `data-and-target-review.md` | |
| 대기 | 서빙 플랫폼 선정 및 Docker 배포 테스트 | #102 | 서빙 | `serving-platform.md` | |
| 완료 | 옷 겹침 사진 거절(GARMENTS_OVERLAP). AI팀 확인과 실제 사진 측정 대기 | BE#11 | F-201, F-202 | `garment-overlap-reject.md` | `261202-1400-01-garment-overlap-reject.md` |

## 나중에 해결 (11/26 정리, `261126-1200-01-handoff-1126.md`)

| 상태 | 작업 | 관련 |
| --- | --- | --- |
| 보류 | 티셔츠 ↔ 셔츠 구분 (사용자: 나중에 해결) | 태깅 소분류 |
| 보류 | 와이드·카고 팬츠를 반바지로 보는 문제(소분류 확장 후보) | 태깅 소분류 |
| 보류 | 가디건을 상의로 보는 대분류 오류 | 검출 |
| 결정 대기 | 오프숄더 판정 방식(지금은 꺼 둠) | #121, #123 |
| 결정 대기 | 이너 소분류·레이어드 이너 슬롯 정리(사용자: 이너는 안 할 것 같음). 레이어드 키는 `[y2k_vintage, bohemian]`(사용자 결정 12/11)(`261202-1004-01-recommend-style-mix.md`) | #115 |
| 보류 | 신발·가방 배경 제거 | 분석 파이프라인 |

## P1 — 오픈 베타 전

| 상태 | 작업 | 이슈 | 관련 기능 | 파일 | 완료 Report |
| --- | --- | --- | --- | --- | --- |
| 대기 | LLM 스타일리스트 코멘트 — 모델 선정 + 프로토타입 | #103 | F-303 | `llm-stylist-comment.md` | |
| 대기 | 내 옷장으로 따라입기 유사도 검색 — 대안 조사 + 구현 | #104 | F-402 | `followalong-similarity.md` | |
| 완료 | 추천 1차 규칙: 추운 날 반팔·얇은 아우터 빼기 (기온별 옷차림표 기준 -2°C, PR #157) | — | F-302, F-304 | — | `261202-1500-01-cold-weather-rules.md` |
| 완료 | 추천 2차 LLM 검수 + `/v1/recommend/daily` (사용자 결정 12/02). 백엔드 7시 배치 연결은 백엔드 | — | F-302 | — | `261202-1700-01-recommend-llm-review.md` |
| 완료 | 옷장 빈틈 분석 `/v1/wardrobe/gaps` (추구미별 대표 아이템 목록은 초안 그대로 사용자 승인 12/04) | — | F-302 | — | `261203-1839-01-wardrobe-gaps.md` |
| 완료 | 태깅 모델 나눠 쓰기: SigLIP(분류·속성·임베딩) + FashionCLIP(추구미, 보정) + 따라입기 무늬 가산점 (사용자 12/04). 서빙 GPU 시간 측정은 남음 | — | F-203, F-402 | — | `261204-1020-01-siglip-attrs-fashionclip-style.md` |
| 대기 | 추천 점수 고도화 — 임베딩 유사도 + 가중치 | #106 | F-302 | `recommend-scoring-v1.md` | |

## 조사/실험

| 상태 | 작업 | 이슈 | 관련 기능 | 파일 | 완료 Report |
| --- | --- | --- | --- | --- | --- |
| 완료 | 상의·하의 어울림 점수(compatibility) 실험 — 추천 연결 여부는 추천 담당이 판단 | #91 | F-302 | `outfit-compatibility.md` | `261125-1041-01-outfit-compatibility.md` |
| 진행중 | 추구미 7종 제안·측정 (K-Fashion 5종 비교 완료, 레퍼런스 사진 대기) | #111 | F-203, F-302 | — | `261126-0310-01-style7-eval.md` |
| 대기 | 오진율 개선 — 슬롯별 피드백 루프 설계 조사 | #105 | F-302 | `feedback-loop-design.md` | |
| 대기 | 누끼 모델 후보 비교 (MobileSAM, SAM 2 tiny) | #41 | F-202 | — | |
| 보류 | FashionCLIP 임베딩 위에 linear probe 학습 검토 | #34 | F-203 | — | |
| 완료(접음) | 소분류 관찰 규칙(BE#46 판정 가이드 참고) — 효과 없어 코드 넣지 않음 | #205 | F-203 | — | `261211-1552-01-observation-rules.md` |

## 완료

| 상태 | 작업 | 완료 Report |
| --- | --- | --- |
| 완료 | 1차 멘토링 피드백 후 AI 파트 기획 정리 (#109) | `261125-2258-01-mentoring-feedback-ai-plan.md` |
| 완료 | 입력 이미지 검증 모듈 (T7) | `261123-1535-01-input-image-validation.md` |
| 완료 | YOLO 검출+마스크 모듈 (T8) | `261123-1544-01-yolo-detection.md` |
| 완료 | 02-specs.md를 10/12 회의 결정에 맞게 갱신 (T24) | `261123-1624-01-specs-1012-decisions.md` |
| 완료 | 색상·패턴 추출 (T10) | `261123-1641-01-color-extraction.md` |
| 완료 | "15대 추구미"·TPO 표현 정리 (T22) | `261123-1643-01-docs-wording-cleanup.md` |
| 완료 | 슬롯 대체 후보 랭킹 함수 (T16) | `261123-1953-01-recommend-swap.md` |
| 완료 | K-Fashion 데이터 준비와 FashionCLIP 스타일 평가 | `261031-2152-01-kfashion-style-eval.md` |
| 완료 | 추구미 설명형 프롬프트, 비율 보정 | `261108-0230-01-aesthetic-display.md` |
| 완료 | 추구미를 기본 스타일 5개로 재정의 | `261109-1840-01-base-styles.md` |
| 완료 | 옷 한 벌용 추구미 프롬프트(prompts.item) 작성과 측정 | `261110-0117-01-item-prompts.md` |
