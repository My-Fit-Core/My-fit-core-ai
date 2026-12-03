"""추천 2차 LLM 검수 시연: 예시 옷장(docs/samples/recommend_scenarios.json)으로 1차 → 2차 결과와 토큰 수를 본다.

추구미 3개(미니멀·캐주얼·러블리)를 한 번에 묻는다. 날씨는 예시 그대로(18°C)와 -10°C 눈, 12°C 비.
GEMINI_API_KEY(.env 또는 환경변수)가 없으면 1차 결과만 나온다.

    python scripts/demo_llm_review.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:  # .env의 GEMINI_API_KEY를 읽는다(없으면 환경변수만)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from app.main import _to_scoring_items, _to_scoring_weather
from app.schemas import RecommendRequest
from recommend.review import describe, review, weather_text
from recommend.scoring import Weather, recommend

STYLES = ["minimal", "casual", "feminine"]


def main():
    d = json.loads((ROOT / "docs/samples/recommend_scenarios.json").read_text(encoding="utf-8"))
    req = RecommendRequest(**d[next(iter(d))]["request"])
    wardrobe = _to_scoring_items(req.wardrobe)
    items = {i.id: i for i in wardrobe}
    for weather in (_to_scoring_weather(req.weather), Weather(temp_c=-10, precip_type="snow"), Weather(temp_c=12, precip_type="rain")):
        groups = {k: recommend(wardrobe, weather, k, n=5).outfits for k in STYLES}
        final, reasons, usage = review(groups, wardrobe, weather)
        print(f"\n=== {weather_text(weather)} {reasons or ''}")
        print(f"    토큰: 입력 {usage.get('promptTokenCount', '-')} / 출력 {usage.get('candidatesTokenCount', '-')}")
        for k in STYLES:
            print(f"  [{k}] 1차 후보 5개:")
            for o in groups[k]:
                mark = "→ 최종 " + str(final[k].index(o) + 1) if any(o is f for f in final[k]) else "   빠짐"
                print(f"     {mark}  {describe(o, items)}")


if __name__ == "__main__":
    main()
