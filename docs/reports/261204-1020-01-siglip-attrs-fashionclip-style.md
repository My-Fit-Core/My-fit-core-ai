# 태깅 모델 나눠 쓰기: SigLIP(분류·속성·임베딩) + FashionCLIP(추구미) + 따라입기 무늬 가산점

- 일시: 2026-12-04 10:20
- 작성: AI 파트 (gaeun1961, Claude 정리)
- 관련 기능 ID: F-203, F-402
- 근거: `261202-1700-02-siglip-full-compare.md`(비교·추구미별 보정), `261202-1457-01-material-siglip.md`

## 요약

사용자 결정(12/04): "SigLIP으로 분류하고 FashionCLIP으로 (추구미를) 적중시키자", "따라입기에 무늬도 중요하니 1·2 같이". 두 모델이 잘하는 걸 나눠 맡겼다.

| 맡은 일 | 모델 | 근거 (K-Fashion 확인용 / 레퍼런스 확인용) |
| --- | --- | --- |
| 소분류·속성(재질·무늬·소매·핏·오프숄더) | **SigLIP** | 소분류 상위 3 0.882→0.922, 무늬 0.695→0.722, 재질 0.494→0.584 |
| 추구미 점수 | **FashionCLIP + 추구미별 보정** | 레퍼런스 1위 적중 0.412→0.468(AUC 그대로 0.715) |
| 임베딩(따라입기·유사도) | **SigLIP** | 분류와 같은 계산을 다시 쓴다(추가 시간 0). 무늬·재질을 더 잘 본다 |
| 따라입기 옷 고르기 | 임베딩 + **무늬가 같으면 가산점 0.05** `[숫자]` | 사용자: 따라입기에 무늬가 중요 |

## 변경 내역

- `app/pipeline/siglip.py` (새 파일): SigLIP 로드(GPU 자동), 이미지·문장 임베딩
- `app/pipeline/tagging.py`: `tagging.encoder: siglip`이면 소분류·속성·임베딩을 SigLIP으로, 추구미 점수는 FashionCLIP. `embedding_model()` 추가. 추구미 점수에 `calibration` 반영
- `configs/attributes.yaml` `tagging.encoder: siglip` (fashionclip으로 바꾸면 예전과 같음)
- `configs/styles.yaml` `independent_score.calibration`: 레퍼런스 다듬기용 절반에서 추구미별 평균 − 전체 평균(logit). minimal −0.96, casual 1.02, feminine −1.30, street 1.48, y2k_vintage 2.62, office_classic −1.19, bohemian −1.67
- `app/pipeline/analyze.py`: `embedding_model`이 `marqo-fashion-siglip`(768차원), `model_version`에 `+marqo-fashion-siglip`
- `recommend/similarity.py`, `app/main.py` `/v1/follow`: 옷장·포스트 옷의 `pattern`이 둘 다 있고 같으면 코사인 +0.05(similarity는 1을 넘지 않음)
- `requirements-ml.txt`: `open_clip_torch`, 서버 시작 시 SigLIP도 미리 불러옴
- `scripts/measure_analyze_time.py` (새 파일): 서빙 GPU에서 두 조합 시간 비교
- 테스트: 추구미 보정, SigLIP 버전 일치, 따라입기 무늬 가산점, 임베딩 차원

## 시간 (이 노트북 CPU, 레퍼런스 사진 3장, 첫 장 제외)

| 조합 | 사진 한 장 | 옷 한 벌 |
| --- | ---: | ---: |
| SigLIP 분류 + FashionCLIP 추구미(지금) | 3.68초 | 1.56초 |
| FashionCLIP만(예전) | 1.15초 | 0.48초 |

서빙 GPU에서 `python scripts/measure_analyze_time.py <사진 폴더>`로 다시 잰다(사진 2장 이상).

## 주의

- 소분류·속성 판정 문장과 `min_prob`은 FashionCLIP 기준이다. SigLIP은 같은 기준에서 판정 비율이 낮다(재질 0.92→0.76, 핏 0.97→0.88). 다시 정할 후보
- 추구미별 보정값은 레퍼런스 사진 87장 정도의 다듬기용 절반에서 구했다. 새 레퍼런스 사진이 쌓이면 다시 구한다
- **백엔드 영향**: 임베딩이 512 → 768차원, `embedding_model`이 `marqo-fashion-siglip`으로 바뀐다. 백엔드가 아직 연결 전이라 지금 바꿨다. 따라입기는 같은 `embedding_model`끼리만 비교해야 한다
- 따라입기 정확도는 아직 재지 않았다. 무늬 가산점 0.05는 측정 없는 초안
