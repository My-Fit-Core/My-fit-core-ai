# 261130-2216-01 추천 엔드포인트 HTTP 레이어 테스트 (T15)

## 작업 범위

`POST /v1/recommend`, `POST /v1/recommend/swap` 엔드포인트 HTTP 레이어 edge case 테스트 추가.
엔드포인트 코드(`app/main.py`)는 T14·T16 완료 시점에 이미 구현되어 있었고, 순수 함수 테스트(`tests/test_recommend.py` 42개)도 존재했다.
T15에서 빠진 것: HTTP 경계 조건(422, 날씨 결측 처리) 테스트와 응답 시간 측정.

## 추가한 테스트 (`tests/test_recommend_endpoint.py`, 8개)

| 테스트 | 확인 내용 | 결과 |
|---|---|---|
| `test_recommend_ok` | 정상 요청 → 200, sets 필드 존재 | 통과 |
| `test_recommend_no_base_returns_422` | 아우터만 있고 뼈대 없음 → 422 | 통과 |
| `test_recommend_weather_missing_temp` | 기온 없음 → 200 + `weather_unavailable` | 통과 |
| `test_recommend_fewer_than_requested` | 옷 2벌 → 200 + `fewer_than_requested` | 통과 |
| `test_recommend_cold_no_outer` | −10°C + 아우터 없음 → 200 + `no_outer_for_cold` | 통과 |
| `test_swap_ok` | 상의 2개 중 1개 교체 → 200, 나머지 1개 반환 | 통과 |
| `test_swap_no_candidates_returns_422` | 교체 슬롯 아이템 없음 → 422 | 통과 |
| `test_recommend_response_time` | ML 없이 1초 이하 | 통과 (avg 2.3ms) |

## 응답 시간 측정 (ML 모델 없이, TestClient)

| 항목 | 값 |
|---|---|
| 평균 | 2.3ms |
| 최대 (5회) | 2.5ms |
| 임계치 | 1,000ms |

ML 모델(FashionCLIP, YOLO) 없이 순수 추천 점수 함수만 돌 때의 수치다.
실서버에서 첫 요청은 `app.main.lifespan`에서 모델을 미리 로드한 뒤 추천만 호출하므로 이 수치와 거의 같다.

## 변경 파일

- `tests/test_recommend_endpoint.py` (신규)
- `docs/tasks.md` T15 완료 처리
- `docs/todo/00-todo-list.md` 상태 갱신
