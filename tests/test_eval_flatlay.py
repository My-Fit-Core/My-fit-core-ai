"""scripts/eval_flatlay_tagging.py 로직 단위 테스트 (모델 불필요)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_flatlay_tagging import summarize


def _r(cat_ok, sub1_ok, sub3_ok, cat="top", sub="tshirt"):
    return {
        "image": "x.jpg",
        "expected_category": cat,
        "expected_subcategory": sub,
        "predicted_category": cat if cat_ok else "bottom",
        "predicted_subcategory": sub if sub1_ok else "other",
        "top3_subcategories": [sub] if sub3_ok else ["other"],
        "category_ok": cat_ok,
        "subcategory_top1_ok": sub1_ok,
        "subcategory_top3_ok": sub3_ok,
        "error": None,
    }


def test_summarize_perfect():
    results = [_r(True, True, True), _r(True, True, True)]
    s = summarize(results)
    assert s["category_accuracy"] == 1.0
    assert s["subcategory_top1_accuracy"] == 1.0
    assert s["valid"] == 2 and s["errors"] == 0


def test_summarize_partial():
    results = [_r(True, True, True), _r(True, False, True), _r(False, False, False)]
    s = summarize(results)
    assert s["category_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["subcategory_top1_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["subcategory_top3_accuracy"] == pytest.approx(2 / 3, abs=1e-4)


def test_summarize_error_excluded():
    results = [_r(True, True, True), {"image": "bad.jpg", "error": "boom", "category_ok": False,
                                       "subcategory_top1_ok": False, "subcategory_top3_ok": False}]
    s = summarize(results)
    assert s["total"] == 2 and s["errors"] == 1 and s["valid"] == 1
    assert s["category_accuracy"] == 1.0


def test_summarize_by_category():
    results = [
        _r(True, True, True, "top", "tshirt"),
        _r(True, False, False, "top", "blouse"),
        _r(True, True, True, "bottom", "jeans"),
    ]
    s = summarize(results)
    assert s["by_category"]["top"]["n"] == 2
    assert s["by_category"]["top"]["subcategory_top1_accuracy"] == 0.5
    assert s["by_category"]["bottom"]["subcategory_top1_accuracy"] == 1.0


def test_load_and_summary_roundtrip(tmp_path):
    from scripts.eval_flatlay_tagging import load_labels

    labels = [
        {"image": "a.jpg", "category": "top", "subcategory": "tshirt"},
        {"image": "b.jpg", "category": "bottom", "subcategory": "jeans"},
    ]
    p = tmp_path / "labels.json"
    p.write_text(json.dumps(labels), encoding="utf-8")
    loaded = load_labels(p)
    assert loaded == labels
