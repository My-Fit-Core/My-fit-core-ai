#!/bin/bash
# 컨테이너 콜드 스타트 시간 측정 (T19)
# 사용: bash scripts/measure_coldstart.sh [image_name]
# 출력: 컨테이너 시작 → /health 첫 성공까지 걸린 ms
#
# 예시:
#   docker build -t myfit-ai .
#   bash scripts/measure_coldstart.sh myfit-ai
#
# 볼륨 마운트로 HuggingFace 캐시 재사용:
#   EXTRA_ARGS="-v hf-cache:/cache/huggingface" bash scripts/measure_coldstart.sh myfit-ai

set -euo pipefail

IMAGE=${1:-myfit-ai:latest}
PORT=18001

START_MS=$(date +%s%3N)
CID=$(docker run -d --rm -p "${PORT}:8000" ${EXTRA_ARGS:-} "$IMAGE")
echo "컨테이너 시작: ${CID:0:12}"

until curl -sf "http://localhost:${PORT}/health" > /dev/null 2>&1; do
    sleep 1
done

END_MS=$(date +%s%3N)
ELAPSED=$((END_MS - START_MS))

echo "콜드 스타트: ${ELAPSED}ms ($(( ELAPSED / 1000 ))s)"
curl -s "http://localhost:${PORT}/health" | python3 -m json.tool

docker stop "$CID" > /dev/null
echo "컨테이너 종료"
