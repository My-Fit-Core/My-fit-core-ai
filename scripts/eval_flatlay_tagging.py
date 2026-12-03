"""Flat Lay 사진 기준 태깅 정확도 측정 (#99).

K-Fashion 착용 사진(eval_item_attributes_kfashion.py)과 달리, 실제 서비스 입력에 가까운
흰 배경 플랫레이·상품 사진으로 대분류·소분류 정확도를 잰다. 검출 단계가 없다(사진 한 장 = 옷 한 벌).

사용법:
    python scripts/eval_flatlay_tagging.py --images-dir path/to/images --labels labels.json

labels.json 형식 (이미지마다 한 줄):
    [
      {"image": "top_tshirt_001.jpg", "category": "top", "subcategory": "tshirt"},
      {"image": "bottom_jeans_002.jpg", "category": "bottom", "subcategory": "jeans"},
      ...
    ]

이미지 경로: --images-dir 기준 상대 경로 또는 절대 경로.
category·subcategory는 configs/categories.yaml의 값이어야 한다.

결과: stdout 요약 + --output-dir에 results.json (기본 outputs/flatlay_eval/).
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_labels(labels_path: Path) -> list[dict]:
    return json.loads(labels_path.read_text(encoding="utf-8"))


def eval_one(image_path: Path, expected_category: str, expected_subcategory: str) -> dict:
    """이미지 하나를 태깅하고 정답과 비교한다."""
    from app.pipeline.tagging import tag_item

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    mask = np.ones((h, w), dtype=bool)
    bbox = (0.0, 0.0, float(w), float(h))

    try:
        result = tag_item(img, bbox, mask, category=None)
    except Exception as e:
        return {
            "image": image_path.name,
            "expected_category": expected_category,
            "expected_subcategory": expected_subcategory,
            "error": str(e),
            "category_ok": False,
            "subcategory_top1_ok": False,
            "subcategory_top3_ok": False,
        }

    top3_subs = [c["subcategory"] for c in result.category_candidates[:3]]
    return {
        "image": image_path.name,
        "expected_category": expected_category,
        "expected_subcategory": expected_subcategory,
        "predicted_category": result.category,
        "predicted_subcategory": result.subcategory,
        "top3_subcategories": top3_subs,
        "category_ok": result.category == expected_category,
        "subcategory_top1_ok": result.subcategory == expected_subcategory,
        "subcategory_top3_ok": expected_subcategory in top3_subs,
        "error": None,
    }


def summarize(results: list[dict]) -> dict:
    total = len(results)
    errors = sum(1 for r in results if r.get("error"))
    valid = [r for r in results if not r.get("error")]
    n = len(valid)

    cat_ok = sum(r["category_ok"] for r in valid)
    sub1_ok = sum(r["subcategory_top1_ok"] for r in valid)
    sub3_ok = sum(r["subcategory_top3_ok"] for r in valid)

    # 대분류별 소분류 1위 정확도
    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in valid:
        by_category[r["expected_category"]].append(r["subcategory_top1_ok"])

    return {
        "total": total,
        "errors": errors,
        "valid": n,
        "category_accuracy": round(cat_ok / n, 4) if n else 0,
        "subcategory_top1_accuracy": round(sub1_ok / n, 4) if n else 0,
        "subcategory_top3_accuracy": round(sub3_ok / n, 4) if n else 0,
        "by_category": {
            cat: {
                "n": len(vals),
                "subcategory_top1_accuracy": round(sum(vals) / len(vals), 4) if vals else 0,
            }
            for cat, vals in sorted(by_category.items())
        },
    }


def print_summary(summary: dict) -> None:
    n = summary["valid"]
    print(f"\n{'='*50}")
    print(f"총 {summary['total']}장  (유효 {n}장, 오류 {summary['errors']}장)")
    print(f"{'='*50}")
    print(f"대분류 정확도:        {summary['category_accuracy']:.1%}")
    print(f"소분류 Top-1 정확도:  {summary['subcategory_top1_accuracy']:.1%}  (목표 90%)")
    print(f"소분류 Top-3 정확도:  {summary['subcategory_top3_accuracy']:.1%}")
    print()
    if summary["by_category"]:
        print("대분류별 소분류 Top-1:")
        for cat, stat in summary["by_category"].items():
            bar = "✓" if stat["subcategory_top1_accuracy"] >= 0.9 else "✗"
            print(f"  {bar} {cat:12s} {stat['subcategory_top1_accuracy']:.1%}  ({stat['n']}장)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Flat Lay 태깅 정확도 측정")
    parser.add_argument("--images-dir", required=True, type=Path, help="이미지 폴더")
    parser.add_argument("--labels", required=True, type=Path, help="labels.json 경로")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/flatlay_eval")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    print(f"라벨 {len(labels)}장 로드 완료")

    results = []
    for i, item in enumerate(labels, 1):
        img_path = Path(item["image"])
        if not img_path.is_absolute():
            img_path = args.images_dir / img_path
        print(f"[{i}/{len(labels)}] {img_path.name} ...", end=" ", flush=True)
        r = eval_one(img_path, item["category"], item["subcategory"])
        results.append(r)
        if r.get("error"):
            print(f"오류: {r['error']}")
        else:
            status = "✓" if r["subcategory_top1_ok"] else ("△" if r["subcategory_top3_ok"] else "✗")
            print(f"{status}  ({r['predicted_category']}/{r['predicted_subcategory']})")

    summary = summarize(results)
    print_summary(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "results.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out}")


if __name__ == "__main__":
    main()
