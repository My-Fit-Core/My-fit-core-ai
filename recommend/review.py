"""추천 2차: LLM 검수 (12/02 사용자 결정, recommend-llm-rerank).

1차(recommend/scoring.py)가 추구미마다 후보를 넉넉히(기본 5개) 고르면, 후보를 글로 바꿔 LLM에 한 번에 보낸다.
LLM은 날씨·상식에 확실히 안 맞는 후보를 빼고, 추구미마다 어울리는 순서로 최대 n개 번호를 고른다.
- 사진은 보내지 않는다. 옷 종류·소매·사용자 따뜻함·날씨만 보낸다
- 사용자 1명의 추구미 여러 개를 한 번에 묻는다(사용자당 하루 1회, 새벽 미리 계산은 백엔드)
- 키가 없거나, 실패하거나, 답을 못 읽으면 1차 순서 그대로 n개를 돌려준다(서비스는 멈추지 않는다)

환경변수: GEMINI_API_KEY (없으면 LLM_API_KEY). 모델: Gemini Flash-Lite (무료 티어 기준, 사용자 결정)
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable

from recommend.scoring import Item, Outfit, Weather

MODEL = "gemini-flash-lite-latest"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
# 백엔드가 홈 요청마다 부르고 10초를 기다린다(12/16). 꺼져 있다 켜지는 시간(약 5초)을 빼고 남는 만큼만 기다리고,
# 넘으면 1차(규칙) 결과를 그대로 쓴다
TIMEOUT_S = 4.0

SUB_KO = {
    "tshirt": "티셔츠", "shirt": "셔츠", "blouse": "블라우스", "knit": "니트", "hoodie": "후드티",
    "sweatshirt": "맨투맨", "sleeveless": "민소매", "inner_tshirt": "이너 티", "sleeveless_inner": "민소매 이너",
    "jeans": "청바지", "slacks": "슬랙스", "shorts": "반바지", "mini_skirt": "미니스커트",
    "midi_skirt": "미디스커트", "long_skirt": "롱스커트", "mini_dress": "미니원피스", "midi_dress": "미디원피스",
    "long_dress": "롱원피스",
    "jacket": "재킷", "blazer": "블레이저", "coat": "코트", "cardigan": "가디건", "padding": "패딩",
    "baseball_cap": "볼캡", "bucket_hat": "버킷햇", "beanie": "비니", "beret": "베레모", "wide_brim_hat": "챙 넓은 모자",
    "sneakers": "운동화", "flats": "플랫슈즈", "loafers": "로퍼", "heels": "힐", "boots": "부츠", "sandals": "샌들",
}
STYLE_KO = {
    "minimal": "미니멀", "casual": "캐주얼", "feminine": "러블리/페미닌", "street": "걸리시 스트릿",
    "y2k_vintage": "Y2K/빈티지", "office_classic": "오피스/클래식", "bohemian": "보헤미안",
}
PRECIP_KO = {"rain": "비", "snow": "눈", "rain_snow": "비/눈", "shower": "소나기"}
SLOTS = ("top", "inner_top", "bottom", "dress", "outerwear", "shoes")  # 가방·액세서리는 판단에 거의 안 쓰여 뺀다

INSTRUCTION = """너는 한국 패션 스타일리스트다. 오늘 날씨와 추구미별 코디 후보(번호)를 본다.
1. 날씨나 상식에 확실히 안 맞는 후보 번호를 drop에 넣는다(예: 영하에 반팔, 비 오는 날 샌들). 애매하면 빼지 않는다.
2. 추구미마다 drop하지 않은 후보 중 그 추구미에 잘 어울리는 순서로 최대 {n}개를 pick에 넣는다.
JSON만 답한다: {{"drop": [번호], "pick": {{"추구미 키": [번호]}}}}"""

Call = Callable[[str], tuple[str, dict]]


def describe(outfit: Outfit, items: dict[str, Item]) -> str:
    parts = []
    for slot in SLOTS:
        i = items.get(outfit.items.get(slot, ""))
        if not i:
            continue
        name = SUB_KO.get(i.subcategory, i.subcategory)
        tags = [{"short": "반팔", "long": "긴팔"}.get(i.sleeve or "", "")]
        tags.append({"thin": "얇음", "warm": "따뜻함"}.get(i.warmth or "", ""))
        tags = [t for t in tags if t]
        parts.append(f"{name}({','.join(tags)})" if tags else name)
    return " + ".join(parts)


def weather_text(w: Weather) -> str:
    out = []
    if w.temp_c is not None:
        out.append(f"기온 {w.temp_c:.0f}°C")
    if w.feels_like_c is not None:
        out.append(f"체감 {w.feels_like_c:.0f}°C")
    if w.precip_type and w.precip_type != "none":
        out.append(PRECIP_KO.get(w.precip_type, w.precip_type))
    elif w.precip_prob is not None and w.precip_prob >= 60:
        out.append(f"강수확률 {w.precip_prob:.0f}%")
    return ", ".join(out) or "날씨 정보 없음"


def build_prompt(groups: dict[str, list[Outfit]], items: dict[str, Item], weather: Weather, n: int):
    """(프롬프트, 번호 → (추구미 키, 후보)) 를 돌려준다. 번호는 1부터 전체에서 하나씩."""
    lines, index = [INSTRUCTION.format(n=n), f"날씨: {weather_text(weather)}"], {}
    for key, outfits in groups.items():
        lines.append(f"[{key}] {STYLE_KO.get(key, key)}")
        for o in outfits:
            index[len(index) + 1] = (key, o)
            lines.append(f"{len(index)}: {describe(o, items)}")
    return "\n".join(lines), index


def parse(text: str, index: dict, groups: dict[str, list[Outfit]], n: int) -> dict[str, list[Outfit]] | None:
    """LLM 답을 추구미별 코디 목록으로. 형식이 틀리면 None. 남은 자리는 1차 순서로 채운다."""
    try:
        data = json.loads(text.strip().removeprefix("```json").removesuffix("```"))
        drop = {int(x) for x in data.get("drop", [])}
        pick = {k: [int(x) for x in v] for k, v in data.get("pick", {}).items()}
    except (ValueError, AttributeError, TypeError):
        return None
    dropped = [index[x][1] for x in drop if x in index]
    out = {}
    for key, outfits in groups.items():
        nums = [x for x in dict.fromkeys(pick.get(key, [])) if x in index and index[x][0] == key and x not in drop]
        kept = [index[x][1] for x in nums]
        kept += [o for o in outfits if all(o is not k for k in kept) and all(o is not d for d in dropped)]
        out[key] = kept[:n] or outfits[:n]  # 후보를 모두 뺐으면 빈 추천 대신 1차 순서
    return out


def gemini_call(prompt: str) -> tuple[str, dict]:
    import httpx

    key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
    if not key:
        raise RuntimeError("no_api_key")
    resp = httpx.post(
        URL,
        headers={"x-goog-api-key": key},  # 키를 URL에 넣지 않는다(로그에 남지 않게)
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "maxOutputTokens": 200},
        },
        timeout=TIMEOUT_S,
    )
    resp.raise_for_status()
    body = resp.json()
    return body["candidates"][0]["content"]["parts"][0]["text"], body.get("usageMetadata", {})


def review(
    groups: dict[str, list[Outfit]], wardrobe: list[Item], weather: Weather, n: int = 3, call: Call | None = None
) -> tuple[dict[str, list[Outfit]], list[str], dict]:
    """(추구미별 최종 코디, reasons, 토큰 사용량). 실패하면 1차 순서 그대로 n개."""
    fallback = {k: v[:n] for k, v in groups.items()}
    if not any(groups.values()):
        return fallback, [], {}
    prompt, index = build_prompt(groups, {i.id: i for i in wardrobe}, weather, n)
    try:
        text, usage = (call or gemini_call)(prompt)
    except Exception as e:  # 키 없음·한도·네트워크: 1차 결과로 대신한다
        return fallback, ["llm_review_skipped" if str(e) == "no_api_key" else "llm_review_failed"], {}
    out = parse(text, index, groups, n)
    if out is None:
        return fallback, ["llm_review_unreadable"], usage
    return out, [], usage
