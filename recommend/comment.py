"""F-303 LLM 스타일리스트 코멘트.

추천 코디 + 날씨 + 추구미 → 한국어 2~3문장 브리핑.
모델: Gemini Flash Lite (gemini-flash-lite-latest, 가장 저렴 + 빠름, 한국어 품질 충분).
의존성: httpx (requirements.txt에 이미 있음).
환경변수: LLM_API_KEY (Gemini API 키).

LLM_API_KEY가 없으면 빈 문자열을 반환하고 서버는 계속 동작한다.
"""

from __future__ import annotations

import os

import httpx

_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
_MODEL = "gemini-flash-lite-latest"
_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{_MODEL}:generateContent"
_TIMEOUT = 10.0

_CATEGORY_KO = {
    "top": "상의",
    "bottom": "하의",
    "dress": "원피스",
    "outerwear": "아우터",
    "shoes": "신발",
    "bag": "가방",
    "hat": "모자",
    "accessory": "액세서리",
}

_STYLE_KO = {
    "minimal": "미니멀",
    "casual": "캐주얼",
    "feminine": "페미닌",
    "street": "스트리트",
    "y2k_vintage": "Y2K·빈티지",
    "office_classic": "오피스·클래식",
    "bohemian": "보헤미안",
}

_SYSTEM = (
    "당신은 한국 패션 스타일리스트입니다. "
    "10~20대 여성 고객에게 오늘의 추천 코디를 2~3문장으로 짧고 감각적으로 설명합니다. "
    "구체적인 코디 조합을 언급하되, 과하게 설명하지 않습니다. "
    "존댓말을 씁니다."
)


def _build_prompt(
    outfit_categories: list[str],
    style_key: str,
    temp_c: float | None,
    precip_type: str | None,
) -> str:
    outfit_str = " + ".join(_CATEGORY_KO.get(c, c) for c in outfit_categories)
    style_str = _STYLE_KO.get(style_key, style_key)

    weather_parts: list[str] = []
    if temp_c is not None:
        weather_parts.append(f"기온 {temp_c:.0f}°C")
    if precip_type and precip_type not in ("none", None):
        weather_parts.append({"rain": "비", "snow": "눈"}.get(precip_type, precip_type))
    weather_str = ", ".join(weather_parts) if weather_parts else "날씨 정보 없음"

    return (
        f"추구미: {style_str}\n"
        f"날씨: {weather_str}\n"
        f"오늘의 코디 구성: {outfit_str}\n\n"
        "위 코디에 대한 스타일리스트 한마디:"
    )


async def generate_comment(
    outfit_categories: list[str],
    style_key: str,
    temp_c: float | None = None,
    precip_type: str | None = None,
) -> str:
    """코디 카테고리 목록 + 추구미 → 한국어 스타일 코멘트. API 키 없거나 오류 시 ""."""
    if not _API_KEY:
        return ""

    prompt = _build_prompt(outfit_categories, style_key, temp_c, precip_type)
    payload = {
        "system_instruction": {"parts": [{"text": _SYSTEM}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 150, "temperature": 0.9},
    }

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(f"{_URL}?key={_API_KEY}", json=payload)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return ""
