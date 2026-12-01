"""Gemini Vision API로 YOLO 누끼 마스크 보정 실험 (이슈 #144).

정성 실험 — Flat Lay 이미지에서 두 가지를 비교한다:
  1. 의류 검출: YOLO bbox vs Gemini bbox (악세서리 제외 여부)
  2. 마스크 품질: YOLO 마스크에 악세서리가 포함됐는지 Gemini가 판단

사용:
    GEMINI_API_KEY=<key> python scripts/exp_gemini_mask.py ~/Desktop/Flat\\ Lay
    # 출력: ~/Desktop/exp_gemini_mask_out/

정량 비교(IoU)는 테스트셋(#99) 완료 후 추가 예정.
"""

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    sys.exit("google-genai 없음: pip install google-genai")

# YOLO 검출기 (가중치가 있을 때만)
try:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.pipeline.detection import detect as yolo_detect
    _YOLO_OK = True
except Exception as e:
    print(f"YOLO 로드 실패 ({e}) — Gemini 단독 모드로 진행")
    _YOLO_OK = False

# ───────────────────────────── 설정 ──────────────────────────────

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_DETECT_PROMPT = textwrap.dedent("""\
    이 Flat Lay 이미지에서 의류 아이템(상의·하의·아우터·원피스)의 bounding box를
    JSON 배열로 출력해주세요. 악세서리(신발·가방·벨트·모자·시계·선글라스 등)는 제외하세요.

    출력 형식 (반드시 이 JSON만, 설명 없이):
    [{"label": "top|bottom|outerwear|dress", "box_norm": [x1, y1, x2, y2], "note": "한 줄 설명"}]

    좌표는 0~1 사이 정규화 값 (x1,y1 = 좌상단, x2,y2 = 우하단).
    의류가 없으면 빈 배열 []을 출력하세요.
""")

_MASK_PROMPT = textwrap.dedent("""\
    이미지에서 초록색으로 하이라이트된 영역을 확인하세요.
    이 마스크가 의류(옷)만 포함하고 있나요, 아니면 악세서리(신발·가방·벨트·장신구 등)도 섞여 있나요?

    JSON만 출력 (설명 없이):
    {"clean": true|false, "issue": "문제 설명 또는 null", "accessory_in_mask": ["포함된 악세서리 목록"]}
""")

# ───────────────────────────── 헬퍼 ──────────────────────────────

def _setup_gemini() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY 환경변수를 설정하세요.")
    return genai.Client(api_key=key)


def _parse_json(text: str) -> object:
    """Gemini 응답에서 JSON 부분만 추출한다."""
    text = text.strip()
    start = text.find("[") if "[" in text else text.find("{")
    end = (text.rfind("]") if "[" in text else text.rfind("}")) + 1
    if start == -1 or end == 0:
        return None
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return None


def _draw_boxes(img: Image.Image, boxes_norm: list[dict], color: str) -> Image.Image:
    """box_norm 리스트를 이미지에 그린다."""
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    W, H = out.size
    for item in boxes_norm:
        b = item.get("box_norm", [])
        if len(b) != 4:
            continue
        x1, x2 = min(int(b[0]*W), int(b[2]*W)), max(int(b[0]*W), int(b[2]*W))
        y1, y2 = min(int(b[1]*H), int(b[3]*H)), max(int(b[1]*H), int(b[3]*H))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = item.get("label", "") + " " + item.get("note", "")
        draw.text((x1+4, y1+4), label[:30], fill=color)
    return out


def _yolo_to_norm_boxes(dets, W: int, H: int) -> list[dict]:
    return [
        {
            "label": d.df2_class,
            "box_norm": [d.bbox[0]/W, d.bbox[1]/H, d.bbox[2]/W, d.bbox[3]/H],
            "conf": round(d.conf, 2),
            "note": f"conf={d.conf:.2f}",
        }
        for d in dets
    ]


def _make_mask_overlay(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """YOLO bool 마스크를 초록 반투명으로 오버레이한다."""
    overlay = img.copy().convert("RGBA")
    green = Image.new("RGBA", img.size, (0, 200, 0, 0))
    alpha = Image.fromarray((mask * 120).astype("uint8"), "L")
    green.putalpha(alpha)
    return Image.alpha_composite(overlay, green).convert("RGB")


def _side_by_side(*images: Image.Image, labels: list[str] | None = None) -> Image.Image:
    W = sum(i.width for i in images)
    H = max(i.height for i in images) + 30
    out = Image.new("RGB", (W, H), (30, 30, 30))
    draw = ImageDraw.Draw(out)
    x = 0
    for idx, img in enumerate(images):
        out.paste(img, (x, 30))
        if labels:
            draw.text((x + 6, 6), labels[idx], fill="white")
        x += img.width
    return out


# ───────────────────────────── 메인 ──────────────────────────────

def process_image(
    path: Path,
    model: genai.Client,
    out_dir: Path,
    results: list,
) -> None:
    print(f"\n[{path.name}]")
    img = Image.open(path).convert("RGB")
    W, H = img.size

    # ── 1. YOLO 검출 ──────────────────────────────────────────────
    yolo_boxes = []
    yolo_dets = []
    if _YOLO_OK:
        try:
            yolo_dets = yolo_detect(img)
            yolo_boxes = _yolo_to_norm_boxes(yolo_dets, W, H)
            print(f"  YOLO: {len(yolo_dets)}벌 검출")
        except Exception as e:
            print(f"  YOLO 오류: {e}")

    def _call(image: Image.Image, prompt: str) -> tuple[str, float]:
        import io
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        part = genai_types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                resp = model.models.generate_content(
                    model="gemini-3.5-flash-lite", contents=[part, prompt]
                )
                return resp.text, time.perf_counter() - t0
            except Exception as e:
                if attempt == 3 or "503" not in str(e):
                    raise
                time.sleep(5 * (attempt + 1))

    # ── 2. Gemini 의류 검출 ───────────────────────────────────────
    time.sleep(4)  # API rate limit (free tier: 15 req/min)
    gemini_boxes = []
    detect_ms = 0.0
    try:
        raw, detect_ms = _call(img, _DETECT_PROMPT)
        gemini_boxes = _parse_json(raw) or []
        print(f"  Gemini 검출: {len(gemini_boxes)}벌 — {[b.get('label') for b in gemini_boxes]} ({detect_ms*1000:.0f}ms)")
    except Exception as e:
        print(f"  Gemini 검출 오류: {e}")

    # ── 3. YOLO 마스크별 Gemini 품질 검사 ─────────────────────────
    mask_checks = []
    for i, det in enumerate(yolo_dets):
        time.sleep(1)
        overlay = _make_mask_overlay(img, det.mask)
        try:
            raw, mask_ms = _call(overlay, _MASK_PROMPT)
            check = _parse_json(raw) or {"raw": "parse error"}
            check["yolo_class"] = det.df2_class
            check["conf"] = round(det.conf, 2)
            check["latency_ms"] = round(mask_ms * 1000)
            mask_checks.append(check)
            clean = check.get("clean", "?")
            issue = check.get("issue", "")
            print(f"  마스크[{i}] {det.df2_class} conf={det.conf:.2f} → clean={clean} ({mask_ms*1000:.0f}ms) {issue or ''}")
        except Exception as e:
            print(f"  마스크[{i}] Gemini 오류: {e}")

    # ── 4. 시각화 저장 ────────────────────────────────────────────
    yolo_vis = _draw_boxes(img, yolo_boxes, "cyan")
    gemini_vis = _draw_boxes(img, gemini_boxes, "yellow")
    comparison = _side_by_side(
        img.resize((min(W, 500), min(H, 500))),
        yolo_vis.resize((min(W, 500), min(H, 500))),
        gemini_vis.resize((min(W, 500), min(H, 500))),
        labels=["원본", f"YOLO ({len(yolo_boxes)}벌)", f"Gemini ({len(gemini_boxes)}벌)"],
    )
    out_path = out_dir / (path.stem + "_compare.png")
    comparison.save(out_path)
    print(f"  → {out_path.name}")

    results.append({
        "image": path.name,
        "yolo_count": len(yolo_boxes),
        "gemini_count": len(gemini_boxes),
        "detect_latency_ms": round(detect_ms * 1000),
        "yolo_boxes": yolo_boxes,
        "gemini_boxes": gemini_boxes,
        "mask_checks": mask_checks,
    })


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("사용: GEMINI_API_KEY=<key> python scripts/exp_gemini_mask.py <이미지_폴더>")

    src = Path(sys.argv[1])
    if not src.exists():
        sys.exit(f"폴더 없음: {src}")

    images = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        sys.exit(f"이미지 없음: {src}")

    out_dir = Path.home() / "Desktop" / "exp_gemini_mask_out"
    out_dir.mkdir(exist_ok=True)

    model = _setup_gemini()
    results = []

    for img_path in images:
        try:
            process_image(img_path, model, out_dir, results)
        except Exception as e:
            print(f"  건너뜀 ({img_path.name}): {e}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    # ── 요약 출력 ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"처리: {len(results)}장 → {out_dir}")
    dirty = sum(
        1 for r in results
        for c in r["mask_checks"]
        if not c.get("clean", True)
    )
    total_masks = sum(len(r["mask_checks"]) for r in results)
    if total_masks:
        print(f"마스크 품질: {total_masks}개 중 악세서리 혼입 의심 {dirty}개 ({dirty/total_masks*100:.0f}%)")
    yolo_avg = sum(r["yolo_count"] for r in results) / len(results)
    gemini_avg = sum(r["gemini_count"] for r in results) / len(results)
    print(f"평균 검출: YOLO {yolo_avg:.1f}벌 vs Gemini {gemini_avg:.1f}벌")
    latencies = [r["detect_latency_ms"] for r in results if r["detect_latency_ms"] > 0]
    if latencies:
        print(f"Gemini 검출 레이턴시: 평균 {sum(latencies)/len(latencies):.0f}ms / 최소 {min(latencies)}ms / 최대 {max(latencies)}ms")
    print(f"summary → {summary_path}")


if __name__ == "__main__":
    main()
