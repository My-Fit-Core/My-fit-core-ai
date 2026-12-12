"""악세서리 누끼 비교 실험: yolos-fashionpedia vs Gemini Vision (#144).

두 방법 모두 bbox 검출 → rembg 마스크로 실제 누끼를 비교한다.
  A) yolos-fashionpedia: 로컬 추론, 초기 1회 로드 후 빠름
  B) Gemini 2.0 Flash Lite: API 호출, 레이턴시 있음

사용:
    GEMINI_API_KEY=<key> python scripts/exp_accessory_seg.py ~/Desktop/Flat\\ Lay
    # 출력: ~/Desktop/exp_accessory_seg_out/
"""

import io
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ── YOLOS-Fashionpedia ─────────────────────────────────────────────
try:
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    _YOLOS_OK = True
except ImportError:
    print("transformers 없음 — yolos 건너뜀")
    _YOLOS_OK = False

# ── rembg ──────────────────────────────────────────────────────────
try:
    from rembg import remove as rembg_remove
    _REMBG_OK = True
except ImportError:
    print("rembg 없음 — 마스크 없이 bbox만 비교")
    _REMBG_OK = False

# ── Gemini (google-generativeai SDK) ───────────────────────────────
try:
    import google.generativeai as genai
    _GEMINI_OK = True
except ImportError:
    print("google-generativeai 없음 — Gemini 건너뜀")
    _GEMINI_OK = False

# ───────────────────────────── 설정 ──────────────────────────────

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
YOLOS_MODEL = "valentinafeve/yolos-fashionpedia"
GEMINI_MODEL = "gemini-2.0-flash-lite"
CONF_THRESHOLD = 0.5

# Fashionpedia 27개 클래스 중 악세서리 대분류
ACCESSORY_LABELS = {
    "glasses", "hat", "headband, head covering, hair accessory",
    "tie", "glove", "watch", "belt",
    "leg warmer", "tights, stockings", "sock",
    "bag, wallet", "scarf", "umbrella",
}

_GEMINI_DETECT_PROMPT = textwrap.dedent("""\
    이 Flat Lay 이미지에서 악세서리 아이템(모자·가방·스카프·안경·벨트·장갑·시계·
    양말·장신구 등)의 bounding box를 JSON 배열로 출력하세요. 의류(상의·하의·아우터·원피스)는 제외하세요.

    출력 형식 (JSON만, 설명 없이):
    [{"label": "악세서리 종류", "box_norm": [x1, y1, x2, y2]}]

    좌표는 0~1 정규화 (x1,y1=좌상단, x2,y2=우하단). 없으면 [].
""")

# ───────────────────────────── 헬퍼 ──────────────────────────────

def _load_yolos():
    processor = AutoImageProcessor.from_pretrained(YOLOS_MODEL)
    model = AutoModelForObjectDetection.from_pretrained(YOLOS_MODEL)
    model.eval()
    return processor, model

# 프로세스당 1회 로드
_yolos_cache: tuple | None = None
def get_yolos():
    global _yolos_cache
    if _yolos_cache is None:
        print("  [yolos] 모델 로드 중...")
        _yolos_cache = _load_yolos()
    return _yolos_cache


def detect_yolos(img: Image.Image) -> tuple[list[dict], float]:
    """악세서리 bbox 목록과 추론 시간(초) 반환."""
    processor, model = get_yolos()
    inputs = processor(images=img, return_tensors="pt")
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs)
    elapsed = time.perf_counter() - t0

    target_sizes = torch.tensor([img.size[::-1]])
    results = processor.post_process_object_detection(
        outputs, threshold=CONF_THRESHOLD, target_sizes=target_sizes
    )[0]

    W, H = img.size
    boxes = []
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        label_str = model.config.id2label[label.item()]
        if label_str not in ACCESSORY_LABELS:
            continue
        x1, y1, x2, y2 = box.tolist()
        boxes.append({
            "label": label_str,
            "box_norm": [x1/W, y1/H, x2/W, y2/H],
            "conf": round(score.item(), 2),
        })
    return boxes, elapsed


def detect_gemini(img: Image.Image, model) -> tuple[list[dict], float]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            resp = model.generate_content([
                {"mime_type": "image/jpeg", "data": buf.getvalue()},
                _GEMINI_DETECT_PROMPT,
            ])
            elapsed = time.perf_counter() - t0
            text = resp.text.strip()
            start = text.find("[")
            end = text.rfind("]") + 1
            boxes = json.loads(text[start:end]) if start != -1 and end > 0 else []
            return boxes, elapsed
        except Exception as e:
            if attempt == 3 or "503" not in str(e):
                raise
            time.sleep(5 * (attempt + 1))
    return [], 0.0


def _crop_and_mask(img: Image.Image, box_norm: list[float]) -> Image.Image:
    """bbox 크롭 → rembg 누끼 (RGBA)."""
    W, H = img.size
    x1, y1, x2, y2 = (
        max(0, int(box_norm[0] * W)),
        max(0, int(box_norm[1] * H)),
        min(W, int(box_norm[2] * W)),
        min(H, int(box_norm[3] * H)),
    )
    if x2 <= x1 or y2 <= y1:
        return img.crop((0, 0, 1, 1))
    crop = img.crop((x1, y1, x2, y2))
    if _REMBG_OK:
        return rembg_remove(crop)
    return crop.convert("RGBA")


def _draw_boxes(img: Image.Image, boxes: list[dict], color: str) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    W, H = out.size
    for item in boxes:
        b = item.get("box_norm", [])
        if len(b) != 4:
            continue
        x1, y1 = int(b[0]*W), int(b[1]*H)
        x2, y2 = int(b[2]*W), int(b[3]*H)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1+4, y1+4), item.get("label", "")[:20], fill=color)
    return out


def _side_by_side(*images: Image.Image, labels: list[str]) -> Image.Image:
    target_w = 480
    resized = [i.resize((target_w, int(i.height * target_w / i.width))) for i in images]
    H = max(i.height for i in resized) + 28
    W = sum(i.width for i in resized)
    out = Image.new("RGB", (W, H), (30, 30, 30))
    draw = ImageDraw.Draw(out)
    x = 0
    for img, label in zip(resized, labels):
        out.paste(img, (x, 28))
        draw.text((x + 4, 4), label, fill="white")
        x += img.width
    return out


def _mask_grid(masks: list[tuple[str, Image.Image]]) -> Image.Image | None:
    """악세서리별 누끼 썸네일 그리드."""
    if not masks:
        return None
    size = 160
    cols = min(len(masks), 4)
    rows = (len(masks) + cols - 1) // cols
    out = Image.new("RGBA", (cols * size, rows * size), (50, 50, 50, 255))
    draw = ImageDraw.Draw(out)
    for idx, (label, mask_img) in enumerate(masks):
        col, row = idx % cols, idx // cols
        thumb = mask_img.resize((size, size))
        # RGBA → paste on dark bg
        bg = Image.new("RGBA", (size, size), (50, 50, 50, 255))
        bg.paste(thumb, mask=thumb.split()[3] if thumb.mode == "RGBA" else None)
        out.paste(bg.convert("RGB"), (col * size, row * size))
        draw.text((col * size + 2, row * size + 2), label[:18], fill="white")
    return out.convert("RGB")


# ───────────────────────────── 메인 ──────────────────────────────

def process_image(
    path: Path,
    gemini_client,
    out_dir: Path,
    results: list,
) -> None:
    print(f"\n[{path.name}]")
    img = Image.open(path).convert("RGB")

    # ── A. yolos-fashionpedia ──────────────────────────────────────
    yolos_boxes, yolos_ms = [], 0.0
    yolos_masks: list[tuple[str, Image.Image]] = []
    if _YOLOS_OK:
        try:
            yolos_boxes, t = detect_yolos(img)
            yolos_ms = t * 1000
            print(f"  yolos: {len(yolos_boxes)}개 — {[b['label'] for b in yolos_boxes]} ({yolos_ms:.0f}ms)")
            for b in yolos_boxes:
                yolos_masks.append((b["label"], _crop_and_mask(img, b["box_norm"])))
        except Exception as e:
            print(f"  yolos 오류: {e}")

    # ── B. Gemini ──────────────────────────────────────────────────
    gemini_boxes, gemini_ms = [], 0.0
    gemini_masks: list[tuple[str, Image.Image]] = []
    if _GEMINI_OK and gemini_client:
        time.sleep(4)  # free-tier rate limit
        try:
            gemini_boxes, t = detect_gemini(img, gemini_client)
            gemini_ms = t * 1000
            print(f"  gemini: {len(gemini_boxes)}개 — {[b.get('label') for b in gemini_boxes]} ({gemini_ms:.0f}ms)")
            for b in gemini_boxes:
                gemini_masks.append((b.get("label", "?"), _crop_and_mask(img, b["box_norm"])))
        except Exception as e:
            print(f"  gemini 오류: {e}")

    # ── 실제 누끼 PNG 저장 (텍스트 없는 개별 RGBA) ────────────────
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    for tag, item_masks in [("yolos", yolos_masks), ("gemini", gemini_masks)]:
        for idx, (label, mask_img) in enumerate(item_masks):
            safe_label = label.replace(", ", "_").replace(" ", "_")
            fname = f"{path.stem}_{tag}_{safe_label}_{idx}.png"
            mask_img.save(masks_dir / fname)

    # ── 실험 비교 시각화 저장 (bbox + 그리드+텍스트) ──────────────
    yolos_vis = _draw_boxes(img, yolos_boxes, "cyan")
    gemini_vis = _draw_boxes(img, gemini_boxes, "yellow")
    comparison = _side_by_side(
        img,
        yolos_vis,
        gemini_vis,
        labels=[
            "원본",
            f"yolos ({len(yolos_boxes)}개, {yolos_ms:.0f}ms)",
            f"Gemini ({len(gemini_boxes)}개, {gemini_ms:.0f}ms)",
        ],
    )
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(exist_ok=True)
    comparison.save(viz_dir / (path.stem + "_bbox.png"))

    if yolos_masks:
        grid = _mask_grid(yolos_masks)
        if grid:
            grid.save(viz_dir / (path.stem + "_yolos_grid.png"))

    if gemini_masks:
        grid = _mask_grid(gemini_masks)
        if grid:
            grid.save(viz_dir / (path.stem + "_gemini_grid.png"))

    results.append({
        "image": path.name,
        "yolos": {"count": len(yolos_boxes), "latency_ms": round(yolos_ms), "items": yolos_boxes},
        "gemini": {"count": len(gemini_boxes), "latency_ms": round(gemini_ms), "items": gemini_boxes},
    })


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("사용: GEMINI_API_KEY=<key> python scripts/exp_accessory_seg.py <이미지_폴더>")

    src = Path(sys.argv[1])
    if not src.exists():
        sys.exit(f"폴더 없음: {src}")
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        sys.exit(f"이미지 없음: {src}")

    out_dir = Path.home() / "Desktop" / "exp_accessory_seg_out"
    out_dir.mkdir(exist_ok=True)

    gemini_client = None
    if _GEMINI_OK:
        key = os.getenv("GEMINI_API_KEY")
        if key:
            genai.configure(api_key=key)
            gemini_client = genai.GenerativeModel(GEMINI_MODEL)
        else:
            print("GEMINI_API_KEY 없음 — Gemini 건너뜀")

    results = []
    for img_path in images:
        try:
            process_image(img_path, gemini_client, out_dir, results)
        except Exception as e:
            print(f"  건너뜀 ({img_path.name}): {e}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    # ── 요약 ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    n = len(results)
    if not n:
        print("처리된 이미지 없음")
        return

    yolos_lat = [r["yolos"]["latency_ms"] for r in results if r["yolos"]["latency_ms"] > 0]
    gem_lat = [r["gemini"]["latency_ms"] for r in results if r["gemini"]["latency_ms"] > 0]
    yolos_avg = sum(r["yolos"]["count"] for r in results) / n
    gem_avg = sum(r["gemini"]["count"] for r in results) / n

    print(f"처리: {n}장 → {out_dir}")
    print(f"평균 검출: yolos {yolos_avg:.1f}개 / Gemini {gem_avg:.1f}개")
    if yolos_lat:
        print(f"yolos 레이턴시: 평균 {sum(yolos_lat)/len(yolos_lat):.0f}ms (첫 로드 제외 시 더 빠름)")
    if gem_lat:
        print(f"Gemini 레이턴시: 평균 {sum(gem_lat)/len(gem_lat):.0f}ms")
    print(f"summary → {summary_path}")


if __name__ == "__main__":
    main()
