# 261130-2217-01 추천 시나리오 테스트 (T17)

## 작업 범위

`docs/samples/recommend_scenarios.json` 4개 시나리오가 `/v1/recommend`, `/v1/recommend/swap` 엔드포인트를
실제로 통과하는지 테스트 추가. 샘플 JSON은 PR #149에서 작성됨.

## 추가한 테스트 (`tests/test_recommend_scenarios.py`, 4개)

| 시나리오 | 엔드포인트 | 확인 내용 | 결과 |
|---|---|---|---|
| ① 정상 (봄 18°C, 페미닌) | POST /v1/recommend | 200, 3세트, reasons=[] | 통과 |
| ② 옷 적음 (상의+하의 각 1벌) | POST /v1/recommend | 200, `fewer_than_requested` | 통과 |
| ③ 날씨 극단 (−10°C 폭설) | POST /v1/recommend | 200, 3세트, 모든 세트에 아우터 | 통과 |
| ④ swap — 블라우스 교체 | POST /v1/recommend/swap | 200, 후보 3개 | 통과 |

## 샘플 JSON (`docs/samples/recommend_scenarios.json`)

백엔드 담당과 API 계약 검증용. 각 시나리오의 요청·응답 쌍을 담았다.

| 시나리오 | 핵심 |
|---|---|
| 정상 | 1위: 롱드레스+플랫슈즈+숄더백 (페미닌 0.85) |
| 옷 적음 | 1세트만 반환 + `fewer_than_requested` |
| 날씨 극단 | 전 세트에 코트 필수, `diversity_relaxed` |
| swap | 블라우스 빼고 knit→hoodie→tshirt 순 |

## 변경 파일

- `tests/test_recommend_scenarios.py` (신규)
- `docs/tasks.md` T17 완료 처리
- `docs/todo/00-todo-list.md` 상태 갱신
