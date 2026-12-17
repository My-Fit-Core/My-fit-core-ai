"""YOLO(DeepFashion2) 다중 의류 검출 + 자체 마스크 (F-201, F-202).

근거: docs/reports/261108-0305-01-detection-segmentation-poc.md
- 검출과 누끼 마스크는 YOLO seg 하나로, 후처리는 구멍 메우기만 한다.
- 부위는 DeepFashion2 13종 이름 그대로 돌려준다. 서비스 카테고리 매핑은 T2 결정 후.
- 검출 0벌이면 빈 목록. 오류 코드로 바꾸는 건 호출부(T12) 책임이다.
"""

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
# 빈 값(.env.example 복사)도 기본 경로로
WEIGHTS_PATH = Path(
    os.getenv("DETECTOR_WEIGHTS") or ROOT / "weights" / "deepfashion2_yolov8s-seg.pt"
)
# ponytail: PoC(K-Fashion) 값. Flat Lay로 튜닝하게 되면(T5, T13) configs/로 옮긴다
CONF = 0.25

@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # 픽셀 xyxy. 정규화는 API 경계(T6/T12)에서
    conf: float
    df2_class: str  # DeepFashion2 클래스 이름
    mask: np.ndarray  # bool (H, W), 입력 이미지 크기, 구멍 메운 뒤


@functools.cache
def load_detector(weights: Path = WEIGHTS_PATH):
    """프로세스당 1회만 로드한다. 서버 기동 시 미리 부르는 연결은 T12.

    ultralytics가 MPS(Apple Silicon)·CUDA·CPU를 자동 감지한다 (#37).
    """
    from ultralytics import YOLO

    return YOLO(str(weights))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """바깥 윤곽선 안쪽을 모두 채운다 (PoC postprocess_mask의 fill과 같은 방식)."""
    out = mask.astype("uint8")
    if not out.any():
        return mask.astype(bool)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(mask.shape, dtype="uint8")
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


# 치마는 볼록한 모양이라, 윤곽을 볼록하게 감싸 늘어나는 넓이가 이만큼을 넘으면 가운데가 빠진 것으로 본다.
# 레퍼런스 치마 79벌: 정상 0.02~0.11, 가운데가 빠진 2벌 0.60·0.71 (#216, 261216-0021-01-skirt-cutout-gap.md)
# ponytail: 79벌로만 정한 값, T1 바닥 사진이 오면 다시 본다
SKIRT_HULL_GAP = 0.3


def fill_skirt_gap(mask: np.ndarray) -> np.ndarray:
    """바깥과 이어져 fill_holes가 못 메우는 치마 가운데 빈 곳을 볼록 껍질로 메운다(빈 곳이 클 때만)."""
    if not mask.any():
        return mask
    hull = np.zeros(mask.shape, dtype="uint8")
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(mask.astype("uint8"))), 1)
    hull = hull.astype(bool)
    return hull if (hull.sum() - mask.sum()) > SKIRT_HULL_GAP * mask.sum() else mask


def to_detections(
    boxes, confs, class_ids, masks, names, max_items: int
) -> list[Detection]:
    """YOLO 결과 배열을 신뢰도 순 상위 max_items개의 Detection으로 바꾼다."""
    if masks is None:
        return []
    order = sorted(range(len(confs)), key=lambda i: confs[i], reverse=True)[:max_items]
    out = []
    for i in order:
        cls = names[int(class_ids[i])]
        mask = fill_holes(np.asarray(masks[i]).astype(bool))
        if cls == "skirt":
            mask = fill_skirt_gap(mask)
        out.append(
            Detection(bbox=tuple(float(v) for v in boxes[i]), conf=float(confs[i]), df2_class=cls, mask=mask)
        )
    return out


def detect(image: Image.Image, max_items: int = 6) -> list[Detection]:
    """회전 보정된 RGB 이미지(app.pipeline.image_input.validate_image 결과)를 받는다."""
    result = load_detector()(image, conf=CONF, retina_masks=True, verbose=False)[0]
    return to_detections(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().tolist(),
        result.boxes.cls.cpu().tolist(),
        None if result.masks is None else result.masks.data.cpu().numpy(),
        result.names,
        max_items,
    )


# ── 악세서리 검출 (yolos-fashionpedia + rembg) ────────────────────
_FASHIONPEDIA_MODEL = "valentinafeve/yolos-fashionpedia"
_ACCESSORY_CONF = 0.3

# 서비스 category로 매핑. 여기 없는 fashionpedia 레이블은 "accessory"로 간다.
FASHIONPEDIA_TO_CATEGORY: dict[str, str] = {
    "shoe": "shoes",
    "bag, wallet": "bag",
    "hat": "hat",  # 모자는 대분류(12/06)
}
_FASHIONPEDIA_LABELS = {
    "glasses", "hat", "headband, head covering, hair accessory",
    "tie", "glove", "watch", "belt",
    "leg warmer", "tights, stockings", "sock",
    "bag, wallet", "scarf", "umbrella", "shoe",
}


@functools.cache
def load_accessory_detector():
    """프로세스당 1회 로드."""
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    proc = AutoImageProcessor.from_pretrained(_FASHIONPEDIA_MODEL)
    model = AutoModelForObjectDetection.from_pretrained(_FASHIONPEDIA_MODEL)
    model.eval()
    return proc, model


def _bbox_to_full_mask(image: Image.Image, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """bbox 크롭 → rembg alpha → 전체 이미지 크기 bool 마스크."""
    from rembg import remove as rembg_remove
    x1, y1 = max(0, round(bbox[0])), max(0, round(bbox[1]))
    x2, y2 = min(image.width, round(bbox[2])), min(image.height, round(bbox[3]))
    alpha = np.array(rembg_remove(image.crop((x1, y1, x2, y2))).split()[3])
    full = np.zeros((image.height, image.width), dtype=bool)
    h, w = alpha.shape
    full[y1:y1 + h, x1:x1 + w] = alpha > 128
    return full


def detect_accessory(image: Image.Image) -> list[Detection]:
    """yolos-fashionpedia로 악세서리(모자·가방·신발 등) 검출 후 rembg로 마스크를 뽑는다."""
    import torch
    proc, model = load_accessory_detector()
    inputs = proc(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    results = proc.post_process_object_detection(
        outputs, threshold=_ACCESSORY_CONF,
        target_sizes=torch.tensor([image.size[::-1]])
    )[0]

    detections = []
    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        label = model.config.id2label[label_id.item()]
        if label not in _FASHIONPEDIA_LABELS:
            continue
        bbox = tuple(float(v) for v in box.tolist())
        detections.append(Detection(
            bbox=bbox,
            conf=float(score.item()),
            df2_class=label,
            mask=_bbox_to_full_mask(image, bbox),
        ))
    return detections


def detect_all(image: Image.Image, max_items: int = 6) -> list[Detection]:
    """DeepFashion2(의류) 검출. 악세서리는 find_regions에서 detect_accessory로 별도 처리."""
    return detect(image, max_items)
