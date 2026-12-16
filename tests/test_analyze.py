"""분석 파이프라인(app/pipeline/analyze.py)과 콜백 서명(app/callback.py).

모델·네트워크 없이 가짜 검출기·태거·업로드로 확인한다.
"""

import io
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from app.callback import SIGNATURE_HEADER, TIMESTAMP_HEADER, _to_be_payload, send_result, sign, verify
from app.pipeline.analyze import Region, UploadError, cutout_path, cutout_png, run_analysis
from app.pipeline.tagging import TagResult
from app.schemas import AnalyzeRequest, AnalyzeResult, UploadTarget

W, H = 200, 100


def _jpeg(size=(W, H)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _req(n=2, category=None, event_id=None, attempt=None, lease_token=None) -> AnalyzeRequest:
    return AnalyzeRequest(
        job_id="j1",
        image_url="https://s/raw.jpg",
        callback_url="https://b/cb",
        items=[
            {"client_item_key": f"k{i}", "upload_url": f"https://s/k{i}.png?sig=x"} for i in range(n)
        ],
        category=category,
        event_id=event_id,
        attempt=attempt,
        lease_token=lease_token,
    )


def _det(x1, cls="short_sleeved_shirt", conf=0.9, y2=90):
    mask = np.zeros((H, W), dtype=bool)
    mask[10:y2, x1 : x1 + 50] = True
    return SimpleNamespace(bbox=(x1, 10.0, x1 + 50.0, float(y2)), conf=conf, df2_class=cls, mask=mask)


def _tag(image, bbox, mask, category=None, subcategories=None):
    return TagResult(
        category=category or "top",
        subcategory="tshirt",
        category_candidates=[{"category": category or "top", "subcategory": "tshirt", "score": 0.8}],
        style_scores=[{"style_id": 1, "score": 0.4}],
        pattern="solid",
        fit="regular",
        off_shoulder=False,
        sleeve="long",  # 검출기 클래스가 있으면 이 값 대신 그걸 쓴다
        material="cotton_jersey",
        details=[],
        embedding=[1.0, 0.0],
    )


def _colors(image, mask):
    return [("#785028", 1.0)]


class Fake:
    """가짜 다운로드·업로드·검출기. 호출 기록을 남긴다."""

    def __init__(self, detections, fail_upload_keys=(), image=None):
        self.detections = detections
        self.fail = set(fail_upload_keys)
        self.uploads: dict[str, bytes] = {}
        self.max_items = None
        self.image = image if image is not None else _jpeg()

    def fetch(self, url):
        return self.image

    def upload(self, url, png):
        if any(k in url for k in self.fail):
            raise UploadError("503")
        self.uploads[url] = png

    def detect(self, image, max_items):
        self.max_items = max_items
        return self.detections[:max_items]


def _run(req, fake):
    return run_analysis(req, fake.fetch, fake.upload, detect=fake.detect, tag=_tag, colors=_colors, detect_accessory=lambda img: [])


def test_succeeded_two_items():
    fake = Fake([_det(0), _det(100, "trousers", 0.8)])
    res = _run(_req(2), fake)
    assert res.result_status == "succeeded" and not res.errors
    a, b = res.items
    assert (a.client_item_key, a.category, a.sleeve) == ("k0", "top", "short")  # 검출기 소매 우선
    assert (b.client_item_key, b.category) == ("k1", "bottom")
    assert b.sleeve == "long"  # 바지 클래스에는 소매가 없어 태깅 값
    assert a.bbox == [0.0, 0.1, 0.25, 0.9]
    assert a.cutout_path == "https://s/k0.png"  # path가 없으면 쿼리 뺀 업로드 URL
    from app.pipeline.tagging import embedding_model

    assert res.embedding_model == embedding_model()
    png = Image.open(io.BytesIO(fake.uploads["https://s/k0.png?sig=x"]))
    assert png.mode == "RGBA" and png.size == (50, 80)
    AnalyzeResult.model_validate(json.loads(res.model_dump_json()))


def test_detections_capped_by_upload_targets():
    fake = Fake([_det(0), _det(50), _det(100)])
    res = _run(_req(2), fake)
    assert len(res.items) == 2 and [i.bbox[0] for i in res.items] == [0.0, 0.25]


def test_duplicate_detection_dropped():
    """같은 하의를 두 번 잡으면(마스크가 거의 겹침) 신뢰도 높은 하나만 남긴다."""
    fake = Fake([_det(0), _det(100, "trousers", 0.8), _det(105, "skirt", 0.5)])
    res = _run(_req(3), fake)
    assert [i.category for i in res.items] == ["top", "bottom"]


def test_bottom_cut_at_frame_edge_dropped():
    """입은 사진: 상의 바로 아래 하의가 사진 밖으로 잘리면 빼고 상의만 본다."""
    top = _det(100, y2=60)
    pants = _det(100, "trousers", 0.8, y2=H)
    pants.mask[:58] = False  # 상의 아래에서 시작
    pants.bbox = (100.0, 58.0, 150.0, float(H))
    fake = Fake([top, pants])
    res = _run(_req(2), fake)
    assert [i.category for i in res.items] == ["top"]


def _top_from(y1, y2, x1=100, cls="short_sleeved_shirt", w=50):
    d = _det(x1, cls)
    d.mask[:] = False
    d.mask[y1:y2, x1 : x1 + w] = True
    d.bbox = (float(x1), float(y1), float(x1 + w), float(y2))
    return d


def _skirt_from(y1, x1=100, w=50):
    d = _det(x1, "skirt", 0.8)
    d.mask[:] = False
    d.mask[y1:90, x1 : x1 + w] = True
    d.bbox = (float(x1), float(y1), float(x1 + w), 90.0)
    return d


def test_top_sliver_at_frame_top_dropped():
    """입은 사진의 위를 잘라 하의만 올렸는데 상의 밑단이 조금 남으면 그 조각은 뺀다(사용자 12/16). 아우터도 같다."""
    for cls in ("short_sleeved_shirt", "long_sleeved_outwear"):
        res = _run(_req(2), Fake([_top_from(0, 15, cls=cls, w=60), _skirt_from(14)]))
        assert [i.category for i in res.items] == ["bottom"], cls


def test_top_sliver_above_shorts_dropped():
    """반바지 사진(사용자 12/16): 사진이 짧아 조각이 사진 높이의 25%를 넘어도, 하의 엉덩이 폭보다 짧으면 뺀다."""
    res = _run(_req(2), Fake([_top_from(0, 38, w=60), _skirt_from(36)]))
    assert [i.category for i in res.items] == ["bottom"]


def test_top_above_spread_legs_is_kept():
    """다리를 벌리고 앉은 사진: 바지가 옆으로 퍼져 엉덩이 폭이 넓어도, 납작하지 않은 상의(높이/폭 0.9)는 남긴다."""
    res = _run(_req(2), Fake([_top_from(0, 45, x1=70), _skirt_from(43, x1=40, w=110)]))
    assert sorted(i.category for i in res.items) == ["bottom", "top"]


def test_tight_cropped_top_is_kept():
    """상의를 등록하려고 목 아래까지 바짝 자른 사진: 상의가 하의 엉덩이 폭보다 길면 끝에 닿아도 남긴다."""
    res = _run(_req(2), Fake([_top_from(0, 65), _skirt_from(63)]))
    assert [i.category for i in res.items] == ["top", "bottom"]


def test_flatlay_top_touching_top_is_kept():
    """바닥 사진: 위 끝에 닿은 얇은 상의라도 아래에 붙은 하의가 없으면 남긴다."""
    res = _run(_req(2), Fake([_top_from(0, 15, x1=0), _skirt_from(30)]))
    assert sorted(i.category for i in res.items) == ["bottom", "top"]


def test_flatlay_bottom_touching_edge_is_kept():
    """바닥 사진·콜라주: 바지가 사진 끝에 닿아도 위에 붙은 상의가 없으면 남긴다."""
    top = _det(0)  # x 0~50, y 10~90
    pants = _det(100, "trousers", 0.8, y2=H)  # x 100~150, 가로로 안 겹침
    res = _run(_req(2), Fake([top, pants]))
    assert [i.category for i in res.items] == ["top", "bottom"]


def test_single_item_touching_bottom_is_kept():
    """바닥에 펼쳐 꽉 차게 찍은 원피스 한 벌은 끝에 닿아도 남긴다."""
    res = _run(_req(1), Fake([_det(100, "long_sleeved_dress", 0.8, y2=H)]))
    assert res.result_status == "succeeded" and res.items[0].category == "dress"


def test_direct_registration_with_duplicates_uses_first():
    fake = Fake([_det(100, "trousers", 0.9), _det(102, "skirt", 0.5)])
    res = _run(_req(1, category="bottom"), fake)
    assert len(res.items) == 1 and res.items[0].bbox[0] == 0.5


def test_partial_failed_on_upload_error():
    res = _run(_req(2), Fake([_det(0), _det(100)], fail_upload_keys=["k1"]))
    assert res.result_status == "partial_failed"
    assert [i.client_item_key for i in res.items] == ["k0"]
    assert res.errors[0].code == "STORAGE_UNAVAILABLE" and res.errors[0].client_item_key == "k1"


def test_failed_when_no_garment():
    res = _run(_req(2), Fake([]))
    assert res.result_status == "failed" and not res.items
    assert res.errors[0].code == "NO_GARMENT_DETECTED" and res.errors[0].client_item_key is None


def test_failed_when_download_fails():
    fake = Fake([_det(0)])
    fake.fetch = lambda url: (_ for _ in ()).throw(httpx.ConnectError("down"))
    res = _run(_req(1), fake)
    assert res.errors[0].code == "STORAGE_UNAVAILABLE" and res.result_status == "failed"


def test_failed_on_invalid_image():
    res = _run(_req(1), Fake([_det(0)], image=b"not an image"))
    assert res.errors[0].code == "ANALYSIS_FAILED"


def test_direct_registration_without_detection_uses_full_image():
    """신발처럼 검출기에 없는 종류: 사진 전체를 한 벌로, 사용자가 고른 대분류로."""
    fake = Fake([])
    res = _run(_req(1, category="shoes"), fake)
    assert res.result_status == "succeeded"
    item = res.items[0]
    assert item.category == "shoes" and item.bbox == [0.0, 0.0, 1.0, 1.0]


def test_direct_registration_uses_matching_detection():
    """업로드 대상이 1개여도, 신뢰도 1위가 다른 대분류면 그 다음 검출을 본다."""
    fake = Fake([_det(0, "trousers", 0.95), _det(100, "short_sleeved_shirt", 0.6)])
    res = _run(_req(1, category="top"), fake)
    assert len(res.items) == 1 and res.items[0].bbox[0] == 0.5  # 상의 검출 영역


def test_model_error_on_item_is_retryable_code():
    def broken_tag(*a, **k):
        raise RuntimeError("CUDA out of memory")

    fake = Fake([_det(0)])
    res = run_analysis(_req(1), fake.fetch, fake.upload, detect=fake.detect, tag=broken_tag, colors=_colors)
    assert res.result_status == "failed" and res.errors[0].code == "MODEL_UNAVAILABLE"


def test_tagger_version_matches():
    from app.pipeline.analyze import TAGGER_VERSION
    from app.pipeline.tagging import MODEL_VERSION

    assert TAGGER_VERSION == MODEL_VERSION


def test_cutout_path_prefers_backend_path():
    t = UploadTarget(client_item_key="k", upload_url="https://s/x.png?sig=1", path="cutout/x.png")
    assert cutout_path(t) == "cutout/x.png"


# ── 콜백 ─────────────────────────────────────────────────────────


def test_sign_verify_roundtrip():
    body = b'{"job_id":"j1"}'
    headers = sign(body, "key", 1_000)
    assert headers[SIGNATURE_HEADER].startswith("sha256=")
    assert verify(body, headers, "key", now=1_100)
    assert not verify(body + b" ", headers, "key", now=1_100)  # 본문이 바뀌면 실패
    assert not verify(body, headers, "other", now=1_100)
    assert not verify(body, headers, "key", now=1_000 + 301)  # 5분 초과


def _result():
    return AnalyzeResult(job_id="j1", result_status="failed", model_version="m")


def test_send_result_signs_and_retries(monkeypatch):
    monkeypatch.setenv("AI_CALLBACK_HMAC_SECRET", "key")
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(500 if len(seen) < 3 else 200)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert send_result("https://b/cb", _result(), _req(), client, sleep=lambda s: None)
    assert len(seen) == 3
    last = seen[-1]
    headers = {TIMESTAMP_HEADER: last.headers[TIMESTAMP_HEADER], SIGNATURE_HEADER: last.headers[SIGNATURE_HEADER]}
    assert verify(last.content, headers, "key", now=int(last.headers[TIMESTAMP_HEADER]))


def test_send_result_invalid_url_does_not_raise(monkeypatch):
    monkeypatch.delenv("AI_CALLBACK_HMAC_SECRET", raising=False)
    with httpx.Client() as client:
        assert not send_result("not a url", _result(), _req(), client, sleep=lambda s: None)


def test_send_result_gives_up(monkeypatch):
    monkeypatch.delenv("AI_CALLBACK_HMAC_SECRET", raising=False)
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))) as client:
        assert not send_result("https://b/cb", _result(), _req(), client, sleep=lambda s: None)


def test_to_be_payload_shape():
    from app.schemas import AnalyzedItem, ColorInfo, StyleScore
    result = AnalyzeResult(
        job_id="j1",
        result_status="succeeded",
        model_version="tagger+detector",
        items=[
            AnalyzedItem(
                client_item_key="k0",
                cutout_path="path/k0.png",
                bbox=[0.1, 0.1, 0.5, 0.9],
                category="top",
                subcategory="tshirt",
                colors=[ColorInfo(hex="#ffffff", ratio=1.0)],
                pattern="solid",
                style_scores=[StyleScore(style_id=1, score=0.8)],
            )
        ],
    )
    req = _req(event_id="ev1", attempt=1, lease_token="tok")
    p = _to_be_payload(result, req)
    assert p["result_status"] == "succeeded"
    assert p["model_versions"] == {"analysis": "tagger+detector"}
    assert p["event_id"] == "ev1"
    assert p["attempt"] == 1
    assert p["lease_token"] == "tok"
    item = p["items"][0]
    assert item["mask_object_key"] == "path/k0.png"
    assert item["item_index"] == 0
    assert item["attributes"]["color_hex"] == "#ffffff"
    assert item["attributes"]["subcategory"] == "tshirt"
    assert item["attributes"]["aesthetic_scores"] == [{"style_id": 1, "score": 0.8}]


@pytest.mark.parametrize("cls", ["vest", "sling_dress", "long_sleeved_outwear"])
def test_detector_classes_map_to_known_categories(cls):
    import yaml

    from app.pipeline.analyze import DETECTOR_CLASSES, ROOT

    cats = yaml.safe_load((ROOT / "configs/categories.yaml").read_text(encoding="utf-8"))["categories"]
    assert DETECTOR_CLASSES[cls]["category"] in cats


def test_detector_class_narrows_subcategories():
    seen = []

    def tag(image, bbox, mask, category=None, subcategories=None):
        seen.append((category, subcategories))
        return _tag(image, bbox, mask, category)

    fake = Fake([_det(0, "trousers", 0.95), _det(100, "short_sleeved_shirt", 0.6)])
    run_analysis(_req(2), fake.fetch, fake.upload, detect=fake.detect, tag=tag, colors=_colors)
    assert ("bottom", ["jeans", "slacks"]) in seen and ("top", None) in seen


def test_cutout_png_is_cropped_to_mask_not_bbox():
    """누끼 PNG는 검출 상자가 아니라 옷 픽셀을 모두 담는 가장 작은 사각형이다(#196). 빈 마스크는 실패."""
    import io

    from PIL import Image

    img = Image.new("RGB", (W, H), "white")
    mask = np.zeros((H, W), dtype=bool)
    mask[30:60, 50:90] = True
    png = Image.open(io.BytesIO(cutout_png(img, Region((10.0, 10.0, 150.0, 90.0), mask, "top"))))
    assert png.size == (40, 30) and png.mode == "RGBA"
    assert png.getchannel("A").getextrema() == (255, 255)
    with pytest.raises(ValueError):
        cutout_png(img, Region((10.0, 10.0, 150.0, 90.0), np.zeros((H, W), dtype=bool), "top"))
