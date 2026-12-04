"""exp_accessory_seg 헬퍼 단위 테스트.

YOLOS 모델 로드·rembg 없이 돌아가는 범위만 커버.
실제 추론 통합 테스트는 EXP_ACCESSORY_SAMPLE_IMAGE 지정 시 실행.
"""

import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp_accessory_seg import (
    ACCESSORY_LABELS,
    _crop_and_mask,
    _draw_boxes,
    _mask_grid,
    _side_by_side,
)


# ── 상수 ──────────────────────────────────────────────────────────

def test_accessory_labels_includes_expected():
    assert "hat" in ACCESSORY_LABELS
    assert "bag, wallet" in ACCESSORY_LABELS
    assert "scarf" in ACCESSORY_LABELS
    assert "glasses" in ACCESSORY_LABELS


def test_accessory_labels_excludes_clothing():
    clothing = {"shirt, blouse", "top, t-shirt, sweatshirt", "pants", "dress", "coat"}
    assert clothing.isdisjoint(ACCESSORY_LABELS)


# ── _draw_boxes ────────────────────────────────────────────────────

def test_draw_boxes_empty():
    img = Image.new("RGB", (100, 100), "white")
    out = _draw_boxes(img, [], "cyan")
    assert out.size == img.size
    assert out.mode == "RGB"


def test_draw_boxes_draws_without_crash():
    img = Image.new("RGB", (200, 200), "white")
    boxes = [{"label": "hat", "box_norm": [0.1, 0.1, 0.5, 0.5], "conf": 0.9}]
    out = _draw_boxes(img, boxes, "yellow")
    assert out.size == (200, 200)


def test_draw_boxes_skips_malformed_box():
    img = Image.new("RGB", (100, 100))
    # box_norm이 4개 미만이면 그냥 건너뜀
    boxes = [{"label": "hat", "box_norm": [0.1, 0.1]}]
    out = _draw_boxes(img, boxes, "red")
    assert out.size == (100, 100)


# ── _crop_and_mask ─────────────────────────────────────────────────

def test_crop_and_mask_returns_image():
    img = Image.new("RGB", (200, 200), (100, 150, 200))
    # rembg가 없어도 RGBA crop 반환
    result = _crop_and_mask(img, [0.1, 0.1, 0.5, 0.5])
    assert result.mode in ("RGBA", "RGB")
    assert result.width > 0 and result.height > 0


def test_crop_and_mask_degenerate_box():
    img = Image.new("RGB", (100, 100))
    # x1 == x2 같은 퇴화 bbox → 1x1 반환 (크래시 없어야 함)
    result = _crop_and_mask(img, [0.5, 0.5, 0.5, 0.5])
    assert result.width >= 1 and result.height >= 1


# ── _side_by_side ──────────────────────────────────────────────────

def test_side_by_side_combines_images():
    a = Image.new("RGB", (100, 80), "red")
    b = Image.new("RGB", (100, 80), "blue")
    out = _side_by_side(a, b, labels=["A", "B"])
    assert out.width == 480 * 2  # 각각 480으로 리사이즈 후 합산
    assert out.mode == "RGB"


# ── _mask_grid ─────────────────────────────────────────────────────

def test_mask_grid_empty_returns_none():
    assert _mask_grid([]) is None


def test_mask_grid_single_item():
    thumb = Image.new("RGBA", (50, 50), (255, 0, 0, 200))
    result = _mask_grid([("hat", thumb)])
    assert result is not None
    assert result.mode == "RGB"
    assert result.width == 160 and result.height == 160


def test_mask_grid_multiple_items():
    items = [
        ("hat", Image.new("RGBA", (40, 40), (255, 0, 0, 200))),
        ("bag", Image.new("RGBA", (40, 40), (0, 255, 0, 200))),
        ("scarf", Image.new("RGBA", (40, 40), (0, 0, 255, 200))),
        ("glasses", Image.new("RGBA", (40, 40), (255, 255, 0, 200))),
        ("belt", Image.new("RGBA", (40, 40), (255, 0, 255, 200))),
    ]
    result = _mask_grid(items)
    assert result is not None
    # 5개 → cols=4, rows=2
    assert result.height == 160 * 2


# ── yolos 통합 (모델 있을 때만) ────────────────────────────────────

@pytest.mark.skipif(
    not __import__("os").getenv("EXP_ACCESSORY_SAMPLE_IMAGE"),
    reason="EXP_ACCESSORY_SAMPLE_IMAGE 없음",
)
def test_detect_yolos_on_sample():
    import os
    from scripts.exp_accessory_seg import detect_yolos

    img = Image.open(os.environ["EXP_ACCESSORY_SAMPLE_IMAGE"]).convert("RGB")
    boxes, elapsed = detect_yolos(img)
    assert isinstance(boxes, list)
    assert elapsed > 0
    for b in boxes:
        assert "label" in b and "box_norm" in b
        assert len(b["box_norm"]) == 4
        assert all(0.0 <= v <= 1.0 for v in b["box_norm"])
        assert b["label"] in ACCESSORY_LABELS
