# CPU 테스트·스테이징용. GPU 프로덕션은 베이스를 nvidia/cuda:12.x-cudnn-runtime-ubuntu22.04로 바꾼다.
FROM python:3.11-slim

WORKDIR /srv

# OpenCV headless 의존 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 패키지 먼저 복사 → 소스 변경 시 재설치 없이 레이어 캐시 재사용
COPY requirements-ml.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt

# 소스
COPY app ./app
COPY recommend ./recommend
COPY configs ./configs
COPY scripts ./scripts

# HuggingFace 모델 캐시 위치 (볼륨 마운트 권장: -v hf-cache:/cache/huggingface)
ENV HF_HOME=/cache/huggingface
ENV TRANSFORMERS_CACHE=/cache/huggingface

# 서버 시작 시 모델 미리 로드 — 첫 요청 대기 없음 (02-specs §8)
ENV PRELOAD_MODELS=1

EXPOSE 8000

# start-period: YOLO + FashionCLIP 초기 다운로드 여유 (캐시 있으면 10s면 충분)
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# 가중치는 빌드 시 포함하지 않고 실행 시 다운로드 (gitignore 준수)
CMD ["sh", "-c", "python scripts/download_weights.py && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
