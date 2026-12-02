"""YOLO 마스크 누끼 vs 배경 제거 모델로 경계를 다시 딴 누끼 (#41, 11/29).

YOLO가 찾은 옷마다 박스를 조금 넓혀 잘라 배경 제거 모델(rembg)에 넣고, 나온 마스크를 YOLO 마스크로 묶는다.
- guard: 모델 마스크 ∧ 넓힌 YOLO 마스크 (YOLO 마스크 근처만 남긴다)
- band:  좁힌 YOLO 마스크 ∪ guard (안쪽은 YOLO, 가장자리만 모델)
둘 다 다른 옷의 YOLO 마스크로 번진 부분(내 YOLO 마스크 밖)은 지운다.

두 가지로 본다.
1. K-Fashion(착용 사진) 정답 폴리곤과의 마스크 IoU, 옷 한 벌당 시간 — #41 SAM 비교(261108-0305)와 같은 표본·기준
   정답 폴리곤은 손으로 찍은 다각형이라 경계가 거칠다. IoU는 "옷 영역을 맞게 잡는지"만 보고, 경계가 매끈한지는 2로 본다
2. 레퍼런스 콜라주(바닥·늘어놓은 사진) 비교 이미지: 지금 방식 | 모델별 band. 눈으로 경계를 본다

    pip install rembg onnxruntime   # 실험용, 서비스 의존성 아님. 모델은 ~/.rembg/에 받아진다
    python scripts/eval_cutout_matting.py kfashion --data-dir <K-Fashion validation> --detector <yolo .pt>
    python scripts/eval_cutout_matting.py sheets --files 049.png 108.png
"""

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.detection import fill_holes
from scripts.eval_kfashion_styles import ROOT, open_images
from scripts.eval_segmentation_kfashion import (
    PARTS,
    detect,
    load_image,
    mask_iou,
    match_boxes,
    pick_samples,
    truth_mask,
)

MODELS = ["birefnet-general-lite", "isnet-general-use", "u2netp"]
PAD_RATIO = 0.04  # 박스를 넓히는 비율, 넓힌 YOLO 마스크의 반경도 같다 [숫자]
OUT = ROOT / "outputs/cutout_eval"


def _kernel(r: int):
    r = max(1, r)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def refine(image: Image.Image, mask: np.ndarray, others: np.ndarray, session) -> tuple[dict, float]:
    """한 벌의 YOLO 마스크(이미지 크기 bool)를 모델 마스크로 다시 딴다. (변형별 마스크, 모델 시간)"""
    from rembg import remove

    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    r = round(PAD_RATIO * max(x2 - x1, y2 - y1))
    X1, Y1, X2, Y2 = max(0, x1 - r), max(0, y1 - r), min(image.width, x2 + r), min(image.height, y2 + r)
    t = time.perf_counter()
    matte = np.array(remove(image.crop((X1, Y1, X2, Y2)), session=session, only_mask=True)) >= 128
    dt = time.perf_counter() - t
    full = np.zeros_like(mask)
    full[Y1:Y2, X1:X2] = matte
    m8 = mask.astype(np.uint8)
    grown = cv2.dilate(m8, _kernel(r)).astype(bool)
    shrunk = cv2.erode(m8, _kernel(r)).astype(bool)
    spill = others & ~mask  # 다른 옷 쪽으로 번진 부분
    guard = full & grown & ~spill
    band = fill_holes(shrunk | guard)
    return {"guard": fill_holes(guard), "band": band}, dt


def run_kfashion(args):
    import torch
    from rembg import new_session

    device = "cuda" if torch.cuda.is_available() else "cpu"
    images_zip, samples = pick_samples(args.data_dir, args.images, args.seed)
    detections, _ = detect(args.detector, images_zip, samples, device, 0.25)
    sessions = {m: new_session(m) for m in args.models}
    rows = []
    with open_images(images_zip) as archive:
        for k, (sample, det) in enumerate(zip(samples, detections)):
            if det is None or not det["masks"]:
                continue
            image = load_image(archive, sample)
            masks = [fill_holes(m) for m in det["masks"]]
            matched = match_boxes([p["box"] for p in sample["parts"]], det["boxes"])
            for part, j in zip(sample["parts"], matched):
                if j is None:  # 놓친 옷은 누끼 비교 대상이 아니다(#41에서 따로 셈)
                    continue
                truth = truth_mask(part["points"], sample["size"])
                others = np.zeros_like(masks[j])
                for i, m in enumerate(masks):
                    if i != j:
                        others |= m
                row = {"image_id": sample["record"].image_id, "part": part["part"], "yolo": mask_iou(masks[j], truth)}
                for name, sess in sessions.items():
                    out, dt = refine(image, masks[j], others, sess)
                    row[f"{name}_sec"] = dt
                    for v, m in out.items():
                        row[f"{name}/{v}"] = mask_iou(m, truth)
                rows.append(row)
            print(f"{k + 1}/{len(samples)}", flush=True)

    keys = ["yolo"] + [f"{m}/{v}" for m in args.models for v in ("guard", "band")]
    summary = {"images": len(samples), "parts": len(rows), "seed": args.seed, "device": device, "pad_ratio": PAD_RATIO}
    for key in keys:
        vals = [r[key] for r in rows]
        summary[key] = {
            "mean_iou": mean(vals),
            "median_iou": median(vals),
            "better_than_yolo": sum(r[key] > r["yolo"] + 0.01 for r in rows),
            "worse_than_yolo": sum(r[key] < r["yolo"] - 0.01 for r in rows),
            "by_part": {p: mean(r[key] for r in rows if r["part"] == p) for p in PARTS if any(r["part"] == p for r in rows)},
        }
    for m in args.models:
        secs = [r[f"{m}_sec"] for r in rows][1:]  # 첫 벌(모델 준비 포함)은 뺀다
        summary[f"{m}_sec_per_item"] = {"mean": mean(secs), "median": median(secs), "max": max(secs)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"kfashion_seed{args.seed}_{'+'.join(args.models)}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def _card(img: Image.Image, mask: np.ndarray, w=260):
    ys, xs = np.nonzero(mask)
    rgba = img.convert("RGBA")
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    rgba = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    rgba.thumbnail((w - 16, w - 16))
    card = Image.new("RGB", (w, w), (242, 240, 236))
    card.paste(rgba, ((w - rgba.width) // 2, (w - rgba.height) // 2), rgba)
    return card


def run_sheets(args):
    from rembg import new_session

    from app.pipeline import detection
    from app.pipeline.analyze import find_regions
    from app.schemas import AnalyzeRequest

    sessions = {m: new_session(m) for m in args.models}
    req = AnalyzeRequest(job_id="x", image_url="x", callback_url="x",
                         items=[{"client_item_key": f"k{i}", "upload_url": "m"} for i in range(6)])
    out_dir = OUT / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    w = 260
    for f in args.files:
        img = Image.open(ROOT / "data/reference_styles/images" / f).convert("RGB")
        regs = find_regions(img, req, detection.detect)
        cols = 1 + 2 * len(sessions)
        sheet = Image.new("RGB", (w * cols + 10, (w + 4) * len(regs) + 24), "white")
        d = ImageDraw.Draw(sheet)
        d.text((6, 6), f"{f}   now (YOLO) | " + " | ".join(f"{m} {v}" for m in sessions for v in ("guard", "band")), fill="black")
        for i, r in enumerate(regs):
            others = np.zeros_like(r.mask)
            for o in regs:
                if o is not r:
                    others |= o.mask
            y = 24 + (w + 4) * i
            sheet.paste(_card(img, r.mask, w), (2, y))
            for c, (name, sess) in enumerate(sessions.items()):
                out, dt = refine(img, r.mask, others, sess)
                for v_i, v in enumerate(("guard", "band")):
                    x = 2 + (1 + 2 * c + v_i) * w
                    sheet.paste(_card(img, out[v], w), (x, y))
                d.text((6 + (1 + 2 * c) * w, y + 4), f"{r.category} {dt:.1f}s", fill="black")
        sheet.save(out_dir / f)
        print(out_dir / f, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    k = sub.add_parser("kfashion")
    k.add_argument("--data-dir", type=Path, required=True)
    k.add_argument("--detector", type=Path, required=True)
    k.add_argument("--images", type=int, default=50)
    k.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("sheets")
    s.add_argument("--files", nargs="+", required=True)
    for p in (k, s):
        p.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()
    run_kfashion(args) if args.mode == "kfashion" else run_sheets(args)


if __name__ == "__main__":
    main()
