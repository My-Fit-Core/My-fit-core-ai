"""분석 결과를 백엔드 callback_url로 보낸다 (HMAC 서명, #101).

백엔드 경로에 맞춰 본문과 서명 헤더를 선택한다.
- 키: 환경변수 AI_CALLBACK_HMAC_SECRET (11/25 백엔드 답변)
- 분석 결과 v1은 AnalyzeResult와 x-ai-timestamp, x-ai-signature를 사용한다.
- 기존 워커 경로는 x-worker-timestamp, x-worker-signature를 사용한다.
- 본문은 서명한 바이트 그대로 보낸다. 백엔드는 같은 방식으로 계산해 비교하고, 시각이 5분 넘게 차이 나면 거절한다.
"""

import hashlib
import hmac
import json
import logging
import os
import time

import httpx

from app.schemas import AnalyzeRequest, AnalyzeResult

log = logging.getLogger(__name__)

TIMESTAMP_HEADER = "x-worker-timestamp"
SIGNATURE_HEADER = "x-worker-signature"
V1_CALLBACK_PATH = "/api/internal/ai/analysis-result"
V1_HEADERS = ("x-ai-timestamp", "x-ai-signature")
# ponytail: 재시도 3번, 간격 1·2초 고정. 백엔드가 오래 내려가 있으면 큐·영속 재시도가 필요하다
RETRY_DELAYS = (1.0, 2.0)
TIMEOUT_S = 10.0


def sign(body: bytes, secret: str, timestamp: int, *, header_names=(TIMESTAMP_HEADER, SIGNATURE_HEADER)) -> dict[str, str]:
    mac = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256)
    timestamp_header, signature_header = header_names
    return {
        timestamp_header: str(timestamp),
        signature_header: f"sha256={mac.hexdigest()}",
    }


def verify(body: bytes, headers: dict[str, str], secret: str, now: int, max_age_s: int = 300) -> bool:
    """백엔드 쪽 검증과 같은 규칙. 테스트와 백엔드 참고용."""
    ts = int(headers[TIMESTAMP_HEADER])
    expected = sign(body, secret, ts)[SIGNATURE_HEADER]
    return abs(now - ts) <= max_age_s and hmac.compare_digest(expected, headers[SIGNATURE_HEADER])


def _to_be_payload(result: AnalyzeResult, req: AnalyzeRequest) -> dict:
    """AnalyzeResult → BE analysis-callback.js 포맷 (#168).

    item_index는 AI가 순서대로 부여한다. formality/activity/warmth는 AI 스키마에 없어 None.
    """
    return {
        "job_id": result.job_id,
        "event_id": req.event_id,
        "attempt": req.attempt,
        "lease_token": req.lease_token,
        "status": result.result_status,
        "model_versions": {"analysis": result.model_version},
        "embedding_model": result.embedding_model,
        "items": [
            {
                "client_item_key": item.client_item_key,
                "mask_object_key": item.cutout_path,
                "item_index": idx,
                "attributes": {
                    "category": item.category,
                    "subcategory": item.subcategory,
                    "bbox": item.bbox,
                    "category_candidates": [c.model_dump() for c in item.category_candidates],
                    "color_hex": item.colors[0].hex if item.colors else None,
                    "colors": [c.model_dump() for c in item.colors],
                    "pattern": item.pattern,
                    "fit": item.fit,
                    "off_shoulder": item.off_shoulder,
                    "sleeve": item.sleeve,
                    "material": item.material,
                    "details": item.details,
                    "formality": None,
                    "activity": None,
                    "warmth": None,
                    "aesthetic_scores": [s.model_dump() for s in item.style_scores],
                    "embedding": item.embedding,
                },
            }
            for idx, item in enumerate(result.items)
        ],
        "errors": [e.model_dump() for e in result.errors],
    }


def send_result(url: str, result: AnalyzeResult, req: AnalyzeRequest, client: httpx.Client, sleep=time.sleep) -> bool:
    """서명해서 POST한다. 2xx면 True. 실패하면 재시도 후 로그만 남긴다(알릴 다른 통로가 없다)."""
    secret = os.getenv("AI_CALLBACK_HMAC_SECRET", "")
    try:
        v1 = httpx.URL(url).path.rstrip("/") == V1_CALLBACK_PATH
    except httpx.InvalidURL:
        return False
    if v1 and not secret:
        log.error("분석 결과 v1에 필요한 AI_CALLBACK_HMAC_SECRET이 없습니다")
        return False
    if not secret:
        log.warning("AI_CALLBACK_HMAC_SECRET 없음: 서명 없이 보낸다 (개발용)")
    body = result.model_dump_json().encode() if v1 else json.dumps(_to_be_payload(result, req), ensure_ascii=False).encode()
    header_names = V1_HEADERS if v1 else (TIMESTAMP_HEADER, SIGNATURE_HEADER)
    for retry in range(len(RETRY_DELAYS) + 1):
        headers = {"Content-Type": "application/json"}
        if secret:
            headers |= sign(body, secret, int(time.time()), header_names=header_names)
        try:
            res = client.post(url, content=body, headers=headers, timeout=TIMEOUT_S)
            if res.is_success:
                return True
            log.warning("callback %s: HTTP %s (시도 %d)", result.job_id, res.status_code, retry + 1)
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            log.warning("callback %s: %s (시도 %d)", result.job_id, e, retry + 1)
        if retry < len(RETRY_DELAYS):
            sleep(RETRY_DELAYS[retry])
    log.error("callback 전달 실패: job_id=%s url=%s", result.job_id, url)
    return False
