# 추천 점수: 보조 추구미 섞기, 레이어드 키 정리, 점수 내역 응답

- 일시: 2026-12-02 10:04
- 작성: kimdaeone(백엔드) + Claude Code
- 관련 TODO: `docs/todo/recommend-scoring-v1.md`
- 관련 기능 ID: F-302, F-304 (issue #106)

## 요약

추구미 점수가 메인 추구미만 보던 것을 메인·보조 추구미의 가중합으로 바꿨다(`recommend`, `swap` 둘 다). 7종 키 체계에서 켜지지 않던 레이어드(이너 슬롯)를 7종 키로 켜지게 했다. `/v1/recommend` 응답에 세트별 점수 내역을 선택 필드로 더했다. 기존 필드는 그대로라 백엔드는 바꾸지 않아도 된다.

## 변경 내역

- `recommend/scoring.py`
  - `style_weights(main, subs, cfg)`: 메인·보조 키 → 가중치(합 1). 보조가 없으면 메인 1.0이라 지금과 점수가 같다.
  - `recommend()`, `swap()`에 키워드 인자 `sub_aesthetic_keys`(기본 빈 목록)를 더했다. 기존 호출은 그대로 동작한다.
  - 옷 한 벌 추구미 점수 = Σ 가중치 × 그 추구미 점수. 점수가 없는 추구미는 지금처럼 0으로 센다.
  - 레이어드 조건을 `_Scorer.layered_on()`으로 옮겼다. `include_sub_styles`면 보조 추구미도 본다.
- `configs/recommend.yaml`
  - `style_mix: {main: 0.7, subs: 0.3}` 추가 `[초안]`. 보조가 2개면 0.15씩 나눈다.
  - `layered.aesthetic_keys: [vintage_layered]` → `[y2k_vintage, bohemian]`, `layered.include_sub_styles: true` 추가 `[결정 필요]`.
- `app/main.py`: `sub_style_ids`를 내부 키로 바꿔 넘긴다(추천·교체 둘 다). 모르는 보조 `style_id`는 뺀다. 응답에 점수 내역을 채운다.
- `app/schemas.py`: `OutfitSetOutput`에 `slots`, `aesthetic_score`, `weather_score`, `warmth`, `RecommendResult`에 `target_warmth`, `missing_weather`를 선택 필드로 더했다.
- 문서·샘플: `docs/02-specs.md` API 요약, `docs/api-v1-examples.json` `recommend_result`, `docs/samples/recommend_scenarios.json` 응답을 새 엔진 출력으로 갱신했다.
- 테스트: `tests/test_recommend_style_mix.py` 14개 추가. `tests/test_recommend.py`의 레이어드 테스트 2개를 `vintage_layered` → `y2k_vintage`로 바꿨다.

## 결과·측정치

- `pytest tests/test_recommend.py tests/test_recommend_endpoint.py tests/test_recommend_scenarios.py tests/test_schemas.py tests/test_recommend_style_mix.py`: 84개 통과(기존 70 + 새 14, develop에 #157 머지 후 기준).
- `ruff check recommend app tests`: 통과.
- 시나리오 샘플 변화: ① 페미닌 + 보조 미니멀에서 세 번째 세트 하의가 `bot_001` → `bot_002`로 바뀌었다(미니멀 점수 반영). 점수는 0.85/0.84/0.68 → 0.76/0.75/0.66. ②④는 고른 옷이 같다. ③ 한겨울 폭설은 이 PR이 아니라 #157(추운 날 규칙)로 세트가 바뀌어, 샘플 응답을 지금 develop 출력으로 맞췄다.

## 주요 결정

| 결정 | 근거 | 대안과 버린 이유 |
| --- | --- | --- |
| 메인 0.7 / 보조 0.3, 보조끼리 똑같이 나눔 `[초안]` | 메인이 우선이어야 하고 보조는 맛을 더하는 정도. 숫자는 근거 없음, 테스트셋(#99) 후 조정 | 보조 1개당 고정 비율: 보조 수에 따라 메인 비중이 바뀜 |
| 레이어드 키 `y2k_vintage`, `bohemian` `[결정 필요]` | 5종의 빈티지 레이어드가 7종에서 Y2K/빈티지·보헤미안으로 나뉨(`261126-0310-01-style7-eval.md`, 레퍼런스 평가도 둘을 빈티지 레이어드로 봄) | `y2k_vintage`만: 흙색·넉넉한 레이어드(모리걸 등)가 보헤미안 쪽이라 빠짐 |
| 보조 추구미로도 레이어드를 켬(`include_sub_styles: true`) `[결정 필요]` | 레이어드는 추구미가 아니라 규칙으로 다루기로 함(261125 Report §9-2). 보조로 고른 스타일도 반영 | 메인만: 설정 한 줄(`false`)로 되돌릴 수 있음 |
| 응답 필드는 선택 필드로 추가, `API_VERSION`은 v1 유지 | 기존 필드를 바꾸지 않아 백엔드가 깨지지 않음. 버전을 올리면 URL(`/v1/...`)이 바뀌어 오히려 깨짐 | v2로 올림: 경로 변경이 백엔드에 영향 |
| `missing_weather`는 API 필드 이름으로 돌려줌 | 백엔드가 보낸 이름과 같아야 쓸 수 있음. `pm10`(API에 없음)은 뺌 | 내부 이름(`temp_c` 등): 백엔드가 모르는 이름 |
| 모르는 보조 `style_id`는 뺌 | 점수 0으로 섞이면 메인 점수가 이유 없이 깎임 | 그대로 섞음: 오타 하나로 추천이 바뀜 |

## 후속 작업

- AI 팀 확인: `style_mix` 숫자, 레이어드 키·보조 추구미 포함 여부. 이너 슬롯 자체를 할지는 아직 결정 대기(`00-todo-list.md` "이너 소분류·레이어드 이너 슬롯 정리").
- `/v1/recommend/swap` 응답(`candidates`)에는 점수 내역을 넣지 않았다. 필요하면 같은 방식으로 더한다.
- 임베딩 유사도(#106 나머지)는 테스트셋(#99) 후.
