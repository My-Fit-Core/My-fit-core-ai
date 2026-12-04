"""분석 결과를 백엔드 callback_url로 보낸다 (HMAC 서명, #101).

서명 규칙은 BE analysis-callback.js 구현에 맞춘다 (#168).
- 키: 환경변수 AI_CALLBACK_HMAC_SECRET
- x-worker-timestamp: 보낸 시각(유닉스 초)
- x-worker-signature: "sha256=" + hex(HMAC-SHA256(키, f"{timestamp}.{본문}"))
- 본문은 서명한 바이트 그대로 보낸다. 백엔드는 같은 방식으로 계산해 비교하고, 시각이 5분 넘게 차이 나면 거절한다.
"""

import hashlib
import hmac
import json
import logging
import os
import time

import httpx

from app.schemas import AnalyzeResult

log = logging.getLogger(__name__)

TIMESTAMP_HEADER = "x-worker-timestamp"
SIGNATURE_HEADER = "x-worker-signature"
# ponytail: 재시도 3번, 간격 1·2초 고정. 백엔드가 오래 내려가 있으면 큐·영속 재시도가 필요하다
RETRY_DELAYS = (1.0, 2.0)
TIMEOUT_S = 10.0


def sign(body: bytes, secret: str, timestamp: int) -> dict[str, str]:
    mac = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256)
    return {
        TIMESTAMP_HEADER: str(timestamp),
        SIGNATURE_HEADER: f"sha256={mac.hexdigest()}",
    }


def verify(body: bytes, headers: dict[str, str], secret: str, now: int, max_age_s: int = 300) -> bool:
    """백엔드 쪽 검증과 같은 규칙. 테스트와 백엔드 참고용."""
    ts = int(headers[TIMESTAMP_HEADER])
    expected = sign(body, secret, ts)[SIGNATURE_HEADER]
    return abs(now - ts) <= max_age_s and hmac.compare_digest(expected, headers[SIGNATURE_HEADER])


def _to_be_payload(
    result: AnalyzeResult,
    *,
    event_id: str | None = None,
    attempt: int | None = None,
    lease_token: str | None = None,
) -> dict:
    """AnalyzeResult를 BE analysis-callback.js가 기대하는 포맷으로 변환한다 (#168)."""
    return {
        "job_id": result.job_id,
        "status": result.result_status,
        "model_versions": {"model": result.model_version},
        "event_id": event_id,
        "attempt": attempt,
        "lease_token": lease_token,
        "items": [
            {
                "client_item_key": item.client_item_key,
                "mask_object_key": item.cutout_path,
                "item_index": idx,
                "attributes": {
                    "category": item.category,
                    "color_hex": item.colors[0].hex if item.colors else None,
                    "pattern": item.pattern,
                    "formality": None,
                    "activity": None,
                    "warmth": None,
                    "aesthetic_scores": {s.style_id: s.score for s in item.style_scores},
                },
            }
            for idx, item in enumerate(result.items)
        ],
        "errors": [e.model_dump() for e in result.errors],
    }


def send_result(
    url: str,
    result: AnalyzeResult,
    client: httpx.Client,
    *,
    event_id: str | None = None,
    attempt: int | None = None,
    lease_token: str | None = None,
    sleep=time.sleep,
) -> bool:
    """서명해서 POST한다. 2xx면 True. 실패하면 재시도 후 로그만 남긴다(알릴 다른 통로가 없다)."""
    secret = os.getenv("AI_CALLBACK_HMAC_SECRET", "")
    if not secret:
        log.warning("AI_CALLBACK_HMAC_SECRET 없음: 서명 없이 보낸다 (개발용)")
    body = json.dumps(_to_be_payload(result, event_id=event_id, attempt=attempt, lease_token=lease_token)).encode()
    for i in range(len(RETRY_DELAYS) + 1):
        headers = {"Content-Type": "application/json"}
        if secret:
            headers |= sign(body, secret, int(time.time()))
        try:
            res = client.post(url, content=body, headers=headers, timeout=TIMEOUT_S)
            if res.is_success:
                return True
            log.warning("callback %s: HTTP %s (시도 %d)", result.job_id, res.status_code, i + 1)
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            log.warning("callback %s: %s (시도 %d)", result.job_id, e, i + 1)
        if i < len(RETRY_DELAYS):
            sleep(RETRY_DELAYS[i])
    log.error("callback 전달 실패: job_id=%s url=%s", result.job_id, url)
    return False
