"""F-303 LLM 스타일리스트 코멘트 샘플 품질 평가.

사용법:
  LLM_API_KEY=<gemini-key> python3 scripts/test_comment_samples.py

LLM_API_KEY 없으면 모든 샘플의 comment가 ""이므로 환경변수 설정 필수.
결과는 콘솔에 출력하고 docs/reports/에 기록할 것.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recommend.comment import generate_comment

SAMPLES = [
    # (outfit_categories, style_key, temp_c, precip_type, description)
    (["top", "bottom", "shoes"], "minimal", 20.0, "none", "미니멀 봄 데일리"),
    (["top", "bottom", "outerwear", "shoes", "bag"], "casual", 10.0, "none", "캐주얼 선선한 날"),
    (["dress", "shoes", "bag"], "feminine", 25.0, "none", "페미닌 여름 원피스"),
    (["top", "bottom", "outerwear", "shoes"], "street", 5.0, "none", "스트리트 추운 날"),
    (["top", "bottom", "shoes", "bag"], "y2k_vintage", 18.0, "none", "Y2K 가을"),
    (["top", "bottom", "outerwear", "shoes"], "minimal", 15.0, "rain", "미니멀 비 오는 날"),
    (["dress", "outerwear", "shoes", "bag"], "feminine", 12.0, "none", "페미닌 아우터 레이어"),
    (["top", "bottom", "shoes"], "casual", 28.0, "none", "캐주얼 더운 날"),
    (["top", "bottom", "outerwear", "shoes", "bag"], "office_classic", 15.0, "none", "오피스 출근 코디"),
    (["dress", "shoes"], "bohemian", 22.0, "none", "보헤미안 가벼운 원피스"),
]


async def main():
    if not os.getenv("LLM_API_KEY"):
        print("ERROR: LLM_API_KEY 환경변수를 설정하세요.")
        return

    print(f"모델: gemini-2.0-flash-lite  샘플: {len(SAMPLES)}개\n{'=' * 60}")
    for cats, style, temp, precip, desc in SAMPLES:
        comment = await generate_comment(cats, style, temp, precip)
        outfit_str = " + ".join(cats)
        print(f"\n[{desc}]\n구성: {outfit_str} / {style} / {temp}°C / {precip}")
        print(f"코멘트: {comment if comment else '(empty - API 오류 또는 키 없음)'}")

    print(f"\n{'=' * 60}\n완료. 품질 평가 후 docs/reports/에 Report를 기록하세요.")


if __name__ == "__main__":
    asyncio.run(main())
