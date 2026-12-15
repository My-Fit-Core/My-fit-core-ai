# 하루 추천을 홈 요청마다 쓰기 (`/v1/recommend/daily`)

- 일시: 2026-12-16 04:50
- 작성: Claude (사용자 요청)
- 관련 TODO: `docs/todo/00-todo-list.md` (추천 2차 LLM 검수)
- 관련 기능 ID: F-301, F-302

## 요약

홈에서 추구미 칩을 바꿔도 같은 코디가 나오는 문제와, 2차 LLM 검수가 연결되지 않은 문제를 함께 풀었다. 백엔드가 추구미마다 `/v1/recommend`를 따로 부르던 것을 `/v1/recommend/daily`로 바꾸면, 추구미끼리 겹치는 코디를 빼고 LLM 검수까지 거친 결과를 받는다. AI 쪽은 이 엔드포인트를 요청마다 불러도 되게 다듬었다.

## 변경 내역

- `app/main.py`: `_set_output()`로 한 벌 응답을 묶었다. `/v1/recommend/daily`의 세트도 `slots`, `aesthetic_score`, `weather_score`, `warmth`를 준다(추가만, 계약은 그대로). 백엔드가 설명 문구를 만들 때 쓴다.
- `recommend/review.py`: LLM 대기 시간 `TIMEOUT_S` 20초 → 4초 `[숫자]`. 백엔드가 10초를 기다리고, 꺼져 있던 추천 서버가 켜지는 데 약 5초가 걸린다. 4초를 넘기면 1차(규칙) 결과를 그대로 준다(`review: failed`).
- `tests/test_recommend_endpoint.py`: 하루 추천 세트에 슬롯·점수가 있는지 확인하는 테스트 1개.
- `docs/02-specs.md`: 하루 추천 설명에 요청마다 쓰는 방식을 적었다.

## 결과·측정치

- 테스트: 283 passed, 2 skipped.
- LLM 응답 시간은 로컬에 Gemini 키가 없어 재지 못했다. 배포 뒤 `llm_tokens`와 `review`로 확인한다.

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
| --- | --- | --- |
| 새벽 배치 대신 홈 요청마다 `/daily` 호출 | 마감(12/17) 전에 배치·결과 저장 테이블을 새로 만들기 어렵다. 요청마다 불러도 추구미 순서를 고정하면 1차 규칙의 겹침 제거 결과가 칩마다 같게 나온다 | 새벽 배치: 기획 원안이지만 배치 작업·저장·DB 마이그레이션이 필요하다 |
| LLM 대기 4초 | 백엔드 대기 10초 안에 켜지는 시간까지 들어가야 한다 | 20초 유지: 백엔드가 먼저 포기해 예비 추천으로 넘어간다 |

## 후속 작업

- Modal 비밀값 `myfit-ai-secrets`에 `GEMINI_API_KEY`가 있어야 LLM 검수가 적용된다. 없으면 `review: skipped`로 규칙 결과만 나간다.
- 백엔드 PR: `/v1/recommend/daily` 호출로 전환.
