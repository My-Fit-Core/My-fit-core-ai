"""옷 겹침 거절(app/pipeline/overlap.py, analyze.find_regions). 모델 없이 합성 마스크로 확인한다."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from app.pipeline import analyze, overlap
from app.pipeline.analyze import Region, find_overlaps, run_analysis
from app.pipeline.tagging import TagResult
from app.schemas import AnalyzeRequest, AnalyzeResult

W, H = 240, 240  # work_max_side(256)보다 작아 줄이지 않는다


def _rect(y1, y2, x1, x2) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def _region(mask, category="top") -> Region:
    ys, xs = np.nonzero(mask)
    return Region(
        (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
        mask,
        category,
    )


def _ratios(masks):
    return [r for r, _ in overlap.occlusion(masks)]


def test_separated_garments_pass():
    a, b = _rect(10, 100, 10, 100), _rect(120, 220, 120, 220)
    assert _ratios([a, b]) == [0.0, 0.0]
    assert find_overlaps([_region(a), _region(b)], (W, H)) == []


def test_garments_touching_at_edge_pass():
    a, b = _rect(10, 110, 10, 110), _rect(10, 110, 110, 210)  # x=110에서 맞닿음
    assert _ratios([a, b]) == [0.0, 0.0]


def test_garment_lying_on_another_is_rejected():
    """B가 A 위에 놓여 A의 보이는 마스크에 구멍이 난다. 구멍 면적 = A 실루엣의 10%."""
    a = _rect(20, 120, 20, 120)  # 10000
    b = _rect(50, 75, 50, 90)  # 25×40 = 1000
    a &= ~b  # YOLO 마스크는 보이는 픽셀만 덮는다
    far = _rect(150, 220, 150, 220)
    regions = [_region(a), _region(far, "bottom"), _region(b, "accessory")]
    res = find_overlaps(regions, (W, H))
    assert [o.index for o in res] == [0, 2]
    hidden = res[0]
    assert hidden.overlapped_by == [2] and hidden.occluded_ratio == pytest.approx(0.1)
    assert hidden.bbox == [20 / W, 20 / H, 120 / W, 120 / H]
    assert res[1].category == "accessory" and res[1].occluded_ratio == 0.0


def test_notch_at_edge_is_counted():
    """B가 A의 가장자리를 조금 가려 파인 곳이 생긴다. 닫힘 연산이 메운다."""
    a = _rect(20, 120, 20, 120)
    b = _rect(15, 45, 50, 60)  # A 안쪽 25×10 = 250 (2.5%), 위로 5픽셀 삐져나옴
    a &= ~b
    ratio_a = _ratios([a, b])[0]
    assert ratio_a == pytest.approx(0.025, abs=0.002)


def test_two_small_covers_sum_over_threshold():
    """B와 C가 A를 각각 약 3% 가린다. 합(약 6%)이 5% 이상이라 거절한다."""
    a = _rect(20, 120, 20, 120)
    b, c = _rect(40, 55, 40, 60), _rect(80, 95, 70, 90)  # 각각 300 = 3%
    a &= ~(b | c)
    ratios = _ratios([a, b, c])
    assert ratios[0] == pytest.approx(0.06)
    res = find_overlaps([_region(a), _region(b), _region(c)], (W, H))
    assert res[0].index == 0 and res[0].overlapped_by == [1, 2]
    assert [o.index for o in res] == [0, 1, 2]


def test_overlapping_covers_counted_once():
    """B와 C가 A 위 같은 곳을 함께 가린다. 겹친 부분은 한 번만 센다(합 6%가 아니라 합집합 4%)."""
    a = _rect(20, 120, 20, 120)
    b, c = _rect(40, 55, 40, 60), _rect(45, 60, 40, 60)  # 각각 300, 합집합 20×20 = 400
    a &= ~(b | c)
    assert _ratios([a, b, c])[0] == pytest.approx(0.04)


def test_small_item_between_trouser_legs_passes():
    """바지 다리 사이 틈에 양말이 놓여 있다(다리 위가 아님). 틈은 가려진 면적으로 세지 않는다."""
    pants = (
        _rect(20, 60, 50, 150) | _rect(60, 220, 50, 90) | _rect(60, 220, 110, 150)
    )  # 틈 폭 20
    sock = _rect(100, 180, 94, 106)  # 틈 안, 다리와 4픽셀 떨어짐
    ratios = _ratios([pants, sock])
    assert ratios == [0.0, 0.0]
    assert (
        find_overlaps([_region(pants, "bottom"), _region(sock, "accessory")], (W, H))
        == []
    )


def test_threshold_read_from_config(monkeypatch):
    cfg = yaml.safe_load(overlap.CONFIG_PATH.read_text(encoding="utf-8"))
    assert overlap.REJECT_RATIO == cfg["reject_ratio"] == 0.05
    assert overlap.CLOSING_KERNEL_RATIO == cfg["closing_kernel_ratio"]
    a = _rect(20, 120, 20, 120)
    b = _rect(50, 70, 50, 70)  # 4%: 기준 5%면 통과
    a &= ~b
    regions = [_region(a), _region(b)]
    assert find_overlaps(regions, (W, H)) == []
    monkeypatch.setattr(overlap, "REJECT_RATIO", 0.03)
    assert [o.index for o in find_overlaps(regions, (W, H))] == [0, 1]


def test_large_image_is_downscaled():
    """긴 변이 work_max_side보다 크면 줄여서 계산한다. 비율은 거의 같다."""
    big = np.zeros((1000, 800), dtype=bool)
    big[100:600, 100:600] = True
    cover = np.zeros_like(big)
    cover[200:300, 200:450] = True  # 25000 / 250000 = 10%
    big &= ~cover
    assert overlap.occlusion([big, cover])[0][0] == pytest.approx(0.1, abs=0.01)


# ── run_analysis 연결 ─────────────────────────────────────────────────────────


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (W, H), (120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _req(n=2, category=None) -> AnalyzeRequest:
    return AnalyzeRequest(
        job_id="j1",
        image_url="https://s/raw.jpg",
        callback_url="https://b/cb",
        items=[
            {"client_item_key": f"k{i}", "upload_url": f"https://s/k{i}.png"}
            for i in range(n)
        ],
        category=category,
    )


def _det(mask, cls):
    ys, xs = np.nonzero(mask)
    bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    return SimpleNamespace(bbox=bbox, conf=0.9, df2_class=cls, mask=mask)


def _tag(image, bbox, mask, category=None, subcategories=None):
    return TagResult(
        category=category or "top",
        subcategory="tshirt",
        category_candidates=[],
        style_scores=[],
        pattern="solid",
        fit="regular",
        off_shoulder=False,
        sleeve="long",
        material="cotton_jersey",
        details=[],
        embedding=[1.0, 0.0],
    )


def _run(req, detections):
    uploads = []
    res = run_analysis(
        req,
        fetch=lambda url: _jpeg(),
        upload=lambda url, png: uploads.append(url),
        detect=lambda image, max_items: detections,
        tag=_tag,
        colors=lambda image, mask: [("#785028", 1.0)],
    )
    return res, uploads


def _shirt_under_pants():
    """바닥 사진: 바지 허리가 셔츠 위에 걸쳐 셔츠를 가린다(입은 사진 아님)."""
    shirt = _rect(20, 140, 20, 140)
    pants = _rect(60, 230, 160, 230) | _rect(
        60, 110, 100, 160
    )  # 셔츠 오른쪽을 세로로 가로질러 덮음
    shirt &= ~pants
    return [_det(shirt, "long_sleeved_shirt"), _det(pants, "trousers")]


def test_run_analysis_rejects_overlap():
    res, uploads = _run(_req(2), _shirt_under_pants())
    assert (
        res.result_status == "failed" and res.items == [] and uploads == []
    )  # 업로드·태깅 전에 거절
    (err,) = res.errors
    assert err.code == "GARMENTS_OVERLAP" and err.client_item_key is None
    assert [o.index for o in res.overlaps] == [0, 1]
    assert (
        res.overlaps[0].overlapped_by == [1] and res.overlaps[0].occluded_ratio >= 0.05
    )
    AnalyzeResult.model_validate_json(res.model_dump_json())


def test_worn_photo_is_not_checked():
    """입은 사진(상의 바로 아래 하의): 상의가 하의를 덮어도 검사하지 않는다."""
    top = _rect(20, 120, 60, 180)
    pants = _rect(100, 200, 80, 160)
    pants &= ~top  # 상의 아랫단이 바지 허리를 덮음 (20%)
    res, _ = _run(_req(2), [_det(top, "long_sleeved_shirt"), _det(pants, "trousers")])
    assert (
        res.result_status == "succeeded" and len(res.items) == 2 and res.overlaps == []
    )


def test_user_chosen_category_is_not_checked():
    res, _ = _run(_req(1, category="top"), _shirt_under_pants())
    assert (
        res.result_status == "succeeded" and len(res.items) == 1 and res.overlaps == []
    )


def test_overlaps_default_empty_for_existing_callers():
    res = AnalyzeResult(job_id="j", result_status="succeeded", model_version="m")
    assert res.overlaps == [] and "overlaps" in res.model_dump()


def test_message_is_korean():
    assert "겹쳐" in analyze.OVERLAP_MESSAGE
