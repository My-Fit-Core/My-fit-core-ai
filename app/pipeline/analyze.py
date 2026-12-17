"""분석 파이프라인: 사진 받기 → 검증 → 검출·누끼 → 업로드 → 태깅·색 → 결과 (F-201~203, #101).

입출력은 API v1 스키마(app/schemas.py)다. 네트워크(사진 다운로드, 누끼 업로드)와 모델은
인자로 받아 테스트에서 바꿔 끼울 수 있게 했다. 결과 전달(콜백)은 app/callback.py.
"""

import io
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import yaml
from PIL import Image

from app.pipeline import overlap
from app.pipeline.image_input import ImageValidationError, validate_image
from app.schemas import (
    MAX_ITEMS,
    AnalyzedItem,
    AnalyzeRequest,
    AnalyzeResult,
    CategoryCandidate,
    ColorInfo,
    ErrorCode,
    ErrorDetail,
    GarmentOverlap,
    StyleScore,
    UploadTarget,
)

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
DETECTOR_CLASSES: dict[str, dict] = yaml.safe_load(
    (ROOT / "configs/categories.yaml").read_text(encoding="utf-8")
)["detector_classes"]
DETECTOR_VERSION = "deepfashion2-yolov8s-seg+yolos-fashionpedia"
# 겹침 검사 대상: YOLO(DeepFashion2)가 검출하는 의류 대분류만. 악세서리는 의류 위에 있는 게 자연스럽다.
_CLOTHING_CATS = frozenset(c for v in DETECTOR_CLASSES.values() if (c := v.get("category")))
TAGGER_VERSION = "fashion-clip-vitb32"  # app.pipeline.tagging.MODEL_VERSION과 같아야 한다(테스트가 확인)

# 같은 옷을 두 번 검출한 것으로 보는 기준: 마스크가 작은 쪽의 이 비율 이상 겹치면(같은 대분류) 하나만 남긴다 [숫자]
DUPLICATE_OVERLAP = 0.6
# 아래가 잘린 하의·원피스: 마스크가 사진 맨 아래 이 비율(높이 기준) 안에 닿으면 잘린 것으로 보고 뺀다.
# 입은 사진에서 하의가 프레임 밖으로 나가면 기장·핏을 알 수 없어서다(사용자 의견: 종아리까지 보여야 함).
# ponytail: 프레임 끝에 닿는지로만 본다. 종아리 위치를 직접 보려면 자세 추정 모델이 필요하다
# 바닥 사진·콜라주의 바지도 끝에 닿을 수 있어서, 바로 위에 상의·아우터가 붙어 있을 때(입은 사진)만 뺀다(is_worn_under) [숫자] [결정: 사용자]
BOTTOM_EDGE_RATIO = 0.01
TRUNCATION_CHECKED = {"bottom", "dress"}
# 위가 잘린 상의·아우터 조각: 입은 사진에서 하의만 남기려고 위를 잘라 올리면 상의 밑단만 조금 남는다(사용자 12/16).
# 사진 맨 위에 닿고, 바로 아래 하의·원피스가 붙어 있고, 높이가 그 하의 엉덩이 폭보다 짧고, 납작하면(높이/폭) 조각으로 보고 뺀다.
# 사진 높이와 비교하던 기준(25%)은 반바지 사진에서 사진이 짧아져 조각을 놓쳤다(12/16). 엉덩이 폭은 하의 종류와 상관없이 비슷하다.
# 사용자 반바지 사진(실제 검출): 조각 높이 218~226px, 엉덩이 폭 259px → 약 0.86배. 목 아래까지 자른 상의는 보통 1.2배 이상이라 남는다. [숫자] 초안
TOP_SLIVER_MAX_HIP = 1.0
# 납작함: 조각은 높이/폭 약 0.55(같은 사진). 목 아래에서 자른 실제 상의는 샘플 16장 0.90~1.87.
# 엉덩이 폭만 보면 다리를 벌리고 앉은 사진(바지가 옆으로 퍼짐)에서 상의가 빠져서 함께 본다. [숫자] 초안
TOP_SLIVER_MAX_ASPECT = 0.7
# 엉덩이 폭을 잴 줄: 하의 위에서 이 비율만큼 내려온 곳. 맨 위(허리)는 마스크 끝이 둥글어 폭이 작게 나온다(같은 사진 43~65px)
HIP_LINE_RATIO = 0.25
# 입은 사진인지 가르는 기준(is_worn_under). [숫자] 초안: 레퍼런스 착용 사진·콜라주로만 확인
WORN_OVERLAP_RATIO = 0.5
WORN_GAP_RATIO = 0.05

Fetch = Callable[[str], bytes]
Upload = Callable[[str, bytes], None]


@dataclass
class Region:
    """누끼를 딸 영역 하나. bbox는 픽셀 xyxy, mask는 이미지 크기 bool."""

    bbox: tuple[float, float, float, float]
    mask: np.ndarray
    category: str | None  # 검출기 클래스나 사용자가 정한 대분류
    sleeve: str | None = None  # 검출기 클래스에서 알 수 있을 때만
    subcategories: list[str] | None = None  # 검출기 클래스로 좁힌 소분류 후보(긴 바지·반바지·치마)


class JobError(Exception):
    """사진 전체가 실패한 경우. 결과는 failed가 된다."""

    def __init__(self, code: ErrorCode, message: str, overlaps: list[GarmentOverlap] | None = None):
        super().__init__(message)
        self.code = code
        self.overlaps = overlaps or []


def cutout_png(image: Image.Image, region: Region) -> bytes:
    """마스크 밖을 투명하게 하고, 옷 픽셀을 모두 담는 가장 작은 사각형으로 자른 RGBA PNG.

    검출 상자(bbox)로 자르면 바깥에 투명 여백이 남아 옷장·콜라주 카드에서 옷이 작아 보인다(#196, 프론트 #68).
    콜백의 bbox(원본 사진 기준)·태깅 입력은 그대로다. 마스크가 비면 이 옷만 실패로 처리한다.
    """
    rgba = image.convert("RGBA")
    alpha = Image.fromarray((region.mask.astype(np.uint8) * 255), mode="L")
    rgba.putalpha(alpha)
    box = alpha.getbbox()
    if box is None:
        raise ValueError("마스크가 비어 있어 누끼를 만들 수 없습니다")
    buf = io.BytesIO()
    rgba.crop(box).save(buf, format="PNG")
    return buf.getvalue()


def cutout_path(target: UploadTarget) -> str:
    """백엔드가 path를 주면 그대로, 아니면 upload_url에서 쿼리(서명)를 뺀 값."""
    if target.path:
        return target.path
    parts = urlsplit(target.upload_url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def normalize_bbox(bbox, size: tuple[int, int]) -> list[float]:
    w, h = size
    x1, y1, x2, y2 = bbox
    return [
        min(max(v, 0.0), 1.0) for v in (x1 / w, y1 / h, x2 / w, y2 / h)
    ]


def find_regions(image: Image.Image, req: AnalyzeRequest, detect, detect_accessory=None) -> list[Region]:
    """검출기로 옷 영역을 찾는다. 신뢰도 높은 순, 업로드 대상 개수까지만.

    사용자가 대분류를 정한 직접 등록(req.category)은 한 벌로 본다. 그 대분류의 옷이 검출되면
    그 마스크로 누끼를 따고, 아니면(신발·가방 등 검출기에 없는 종류) 사진 전체를 쓴다.
    ponytail: 검출기에 없는 종류는 배경을 지우지 못한다. 누끼 모델(#41)을 붙이면 여기서 바꾼다.
    """
    full = Region(
        bbox=(0.0, 0.0, float(image.width), float(image.height)),
        mask=np.ones((image.height, image.width), dtype=bool),
        category=req.category,
    )
    # 중복·잘린 옷을 거른 뒤에 업로드 대상 개수로 자르므로 상한까지 받는다(신뢰도 높은 순)
    detections = detect(image, max_items=MAX_ITEMS)
    regions = []
    for d in detections:
        cls = DETECTOR_CLASSES.get(d.df2_class, {})
        regions.append(Region(d.bbox, d.mask, cls.get("category"), cls.get("sleeve"), cls.get("subcategories")))

    # 악세서리·가방·신발: DeepFashion2에 없으므로 yolos-fashionpedia + rembg로 검출
    if req.category in {"accessory", "bag", "shoes", "hat"}:
        if detect_accessory is None:
            from app.pipeline.detection import FASHIONPEDIA_TO_CATEGORY, detect_accessory as _da
            detect_accessory = _da
            _cat_map = FASHIONPEDIA_TO_CATEGORY
        else:
            _cat_map = {}  # 주입된 detect_accessory는 카테고리를 직접 담아 돌려준다고 가정
        for d in detect_accessory(image):
            cat = _cat_map.get(getattr(d, "df2_class", ""), "accessory")
            regions.append(Region(d.bbox, d.mask, cat))

    regions = drop_duplicates(regions)

    if req.category:
        same = [r for r in regions if r.category == req.category]
        return [same[0] if same else full]
    worn = any(r.category in TRUNCATION_CHECKED and is_worn_under(r, regions, image.height) for r in regions)
    regions = [
        r
        for r in regions
        if not (is_cut_at_bottom(r, image.height) and is_worn_under(r, regions, image.height))
        and not is_top_sliver(r, regions, image.height)
    ]
    if not regions:
        raise JobError(ErrorCode.NO_GARMENT_DETECTED, "옷을 찾지 못했습니다")
    # 입은 사진은 상의가 하의를 덮는 것이 자연스러워서 겹침을 검사하지 않는다(결정: 사용자 12/02)
    if not worn:
        # 악세서리는 의류 위에 있는 게 자연스러우므로 의류끼리만 겹침을 검사한다
        clothing = [r for r in regions if r.category in _CLOTHING_CATS]
        overlaps = find_overlaps(clothing, image.size)
        if overlaps:
            raise JobError(ErrorCode.GARMENTS_OVERLAP, OVERLAP_MESSAGE, overlaps)
    return regions[: len(req.items)]


OVERLAP_MESSAGE = "옷이 서로 겹쳐 있습니다. 옷을 떨어뜨려 놓고 사진을 다시 찍어 주세요."


def find_overlaps(regions: list[Region], size: tuple[int, int]) -> list[GarmentOverlap]:
    """가려진 비율이 기준 이상인 옷이 있으면 겹침에 관련된 옷 목록을 돌려준다. 없으면 빈 목록.

    목록에는 기준을 넘은 옷과 그 옷을 가린 옷을 넣는다. index는 regions의 순서(신뢰도 높은 순)다.
    """
    result = overlap.occlusion([r.mask for r in regions])
    over = {i for i, (ratio, _) in enumerate(result) if ratio >= overlap.REJECT_RATIO}
    involved = over | {j for i in over for j in result[i][1]}
    return [
        GarmentOverlap(
            index=i,
            bbox=normalize_bbox(regions[i].bbox, size),
            category=regions[i].category,
            occluded_ratio=round(result[i][0], 3),
            overlapped_by=result[i][1],
        )
        for i in sorted(involved)
    ]


def drop_duplicates(regions: list[Region]) -> list[Region]:
    """같은 옷을 두 번 잡은 검출을 뺀다. 앞(신뢰도 높은 것)을 남긴다."""
    kept: list[Region] = []
    for r in regions:
        area = r.mask.sum()
        dup = any(
            k.category == r.category
            and area > 0
            and (k.mask & r.mask).sum() / min(area, k.mask.sum() or 1) >= DUPLICATE_OVERLAP
            for k in kept
        )
        if not dup:
            kept.append(r)
    return kept


def is_worn_under(region: Region, regions: list[Region], height: int) -> bool:
    """입은 사진처럼 이 하의·원피스 바로 위에 상의·아우터가 붙어 있으면 True.

    바닥 사진·콜라주는 옷이 따로 놓여 있어 위아래로 붙어 있지 않다. 그래서 사진 끝에 닿아도 잘린 옷으로 보지 않는다.
    기준: 위 옷의 아래 끝이 이 옷의 위 끝보다 아래(또는 사진 높이의 WORN_GAP_RATIO 안쪽)이고,
    가로로 좁은 쪽 폭의 WORN_OVERLAP_RATIO 이상 겹친다. [숫자]
    """
    x1, y1, x2, _ = region.bbox
    for up in regions:
        if up is region or up.category not in ("top", "outerwear"):
            continue
        ux1, _, ux2, uy2 = up.bbox
        overlap = min(x2, ux2) - max(x1, ux1)
        narrow = min(x2 - x1, ux2 - ux1)
        if narrow > 0 and overlap / narrow >= WORN_OVERLAP_RATIO and uy2 >= y1 - WORN_GAP_RATIO * height:
            return True
    return False


def hip_width(region: Region) -> int:
    """하의·원피스 마스크의 엉덩이 줄(위에서 HIP_LINE_RATIO) 가로 폭(픽셀)."""
    _, y1, _, y2 = region.bbox
    row = min(region.mask.shape[0] - 1, int(y1 + (y2 - y1) * HIP_LINE_RATIO))
    return int(region.mask[row].sum())


def is_top_sliver(region: Region, regions: list[Region], height: int) -> bool:
    """사진 맨 위에서 잘린 상의·아우터 조각이면 True (바로 아래 하의·원피스가 붙은 입은 사진에서만)."""
    if region.category not in ("top", "outerwear"):
        return False
    x1, y1, x2, y2 = region.bbox
    rows = max(1, round(height * BOTTOM_EDGE_RATIO))
    if not region.mask[:rows].any() or y2 - y1 >= TOP_SLIVER_MAX_ASPECT * (x2 - x1):
        return False
    return any(
        down.category in TRUNCATION_CHECKED
        and is_worn_under(down, [region], height)
        and y2 - y1 < TOP_SLIVER_MAX_HIP * hip_width(down)
        for down in regions
        if down is not region
    )


def is_cut_at_bottom(region: Region, height: int) -> bool:
    """하의·원피스의 마스크가 사진 맨 아래에 닿으면(프레임 밖으로 이어지면) True."""
    if region.category not in TRUNCATION_CHECKED:
        return False
    rows = max(1, round(height * BOTTOM_EDGE_RATIO))
    return bool(region.mask[-rows:].any())


def _analyze_item(image, region: Region, target: UploadTarget, upload: Upload, tag, colors):
    upload(target.upload_url, cutout_png(image, region))
    t = tag(image, region.bbox, region.mask, category=region.category, subcategories=region.subcategories)
    return AnalyzedItem(
        client_item_key=target.client_item_key,
        cutout_path=cutout_path(target),
        bbox=normalize_bbox(region.bbox, image.size),
        category=t.category,
        subcategory=t.subcategory,
        category_candidates=[CategoryCandidate(**c) for c in t.category_candidates],
        colors=[ColorInfo(hex=h, ratio=r) for h, r in colors(image, region.mask)],
        pattern=t.pattern,
        style_scores=[StyleScore(**s) for s in t.style_scores],
        fit=t.fit,
        off_shoulder=t.off_shoulder,
        # 검출기 클래스(short/long sleeved)가 있으면 그걸 쓴다
        sleeve=region.sleeve or t.sleeve,
        material=t.material,
        details=t.details,
        embedding=t.embedding,
    )


def run_analysis(
    req: AnalyzeRequest,
    fetch: Fetch,
    upload: Upload,
    detect=None,
    tag=None,
    colors=None,
    detect_accessory=None,
) -> AnalyzeResult:
    """분석 한 건. 예외를 밖으로 던지지 않고 항상 결과(succeeded/partial_failed/failed)를 돌려준다."""
    from app.pipeline.tagging import embedding_model

    emb_model = embedding_model()
    model_version = f"{TAGGER_VERSION}+{DETECTOR_VERSION}" + (f"+{emb_model}" if emb_model != TAGGER_VERSION else "")

    def failed(code: ErrorCode, message: str, overlaps: list[GarmentOverlap] | None = None) -> AnalyzeResult:
        return AnalyzeResult(
            job_id=req.job_id,
            result_status="failed",
            model_version=model_version,
            errors=[ErrorDetail(code=code, message=message)],
            overlaps=overlaps or [],
        )

    try:
        if detect is None or tag is None or colors is None:
            # ML 패키지는 실제 실행 때만 불러온다(테스트·기본 설치에서는 가짜를 넘긴다)
            try:
                from app.pipeline.color import extract_colors
                from app.pipeline.detection import detect_all as _detect
                from app.pipeline.tagging import tag_item
            except ImportError as e:
                raise JobError(ErrorCode.MODEL_UNAVAILABLE, f"ML 패키지 없음: {e}") from e
            detect, tag, colors = detect or _detect, tag or tag_item, colors or extract_colors
        try:
            data = fetch(req.image_url)
        except Exception as e:  # 네트워크·스토리지 오류는 종류가 많다
            raise JobError(ErrorCode.STORAGE_UNAVAILABLE, f"사진 다운로드 실패: {e}") from e
        try:
            image = validate_image(data).image
        except ImageValidationError as e:
            raise JobError(ErrorCode.ANALYSIS_FAILED, f"사진 규격 오류({e.reason})") from e
        try:
            regions = find_regions(image, req, detect, detect_accessory)
        except (ImportError, OSError, RuntimeError) as e:
            raise JobError(ErrorCode.MODEL_UNAVAILABLE, f"검출 모델 오류: {e}") from e
    except JobError as e:
        return failed(e.code, str(e), e.overlaps)
    except Exception as e:
        log.exception("analysis failed: job_id=%s", req.job_id)
        return failed(ErrorCode.INTERNAL_ERROR, str(e))

    items, errors = [], []
    for region, target in zip(regions, req.items):
        try:
            items.append(_analyze_item(image, region, target, upload, tag, colors))
        except UploadError as e:
            errors.append(_item_error(ErrorCode.STORAGE_UNAVAILABLE, f"누끼 업로드 실패: {e}", target))
        except (ImportError, OSError, RuntimeError) as e:
            # 모델 로드·실행 문제는 재시도하면 될 수 있다
            errors.append(_item_error(ErrorCode.MODEL_UNAVAILABLE, f"태깅 모델 오류: {e}", target))
        except Exception as e:
            log.exception("item failed: job_id=%s key=%s", req.job_id, target.client_item_key)
            errors.append(_item_error(ErrorCode.ANALYSIS_FAILED, str(e), target))

    status = "succeeded" if not errors else "partial_failed" if items else "failed"
    return AnalyzeResult(
        job_id=req.job_id,
        result_status=status,
        model_version=model_version,
        embedding_model=emb_model if items else None,
        items=items,
        errors=errors,
    )


class UploadError(Exception):
    """누끼 업로드 실패. upload 함수가 던진다."""


def _item_error(code: ErrorCode, message: str, target: UploadTarget) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, client_item_key=target.client_item_key)
