"""분석 파이프라인 시간 측정(서빙 GPU용, 12/04). 사진마다 검출 → 누끼 → 태깅 전체 시간을 잰다.

태깅 모델 조합을 바꿔 가며 비교한다: siglip(소분류·속성·임베딩 SigLIP + 추구미 FashionCLIP, 지금 설정) / fashionclip(전부 FashionCLIP).
업로드·콜백은 하지 않는다(사진은 로컬 파일). 첫 사진은 모델 준비 시간이 섞여 따로 표시한다.

    python scripts/measure_analyze_time.py <사진 폴더 또는 파일들> [--encoder siglip fashionclip]
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--encoder", nargs="+", default=["siglip", "fashionclip"], choices=["siglip", "fashionclip"])
    args = ap.parse_args()
    files = [f for p in args.paths for f in (sorted(p.glob("*")) if p.is_dir() else [p])
             if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    if not files:
        raise SystemExit("사진이 없다")

    from app.pipeline import tagging
    from app.pipeline.analyze import run_analysis
    from app.schemas import AnalyzeRequest

    print(f"device={tagging._get_device()} 사진 {len(files)}장")
    req_items = [{"client_item_key": f"k{i}", "upload_url": "http://local/x"} for i in range(6)]
    for enc in args.encoder:
        tagging._load_configs()[2]["encoder"] = enc  # 이 프로세스 안에서만 바꾼다
        secs, items = [], []
        for k, f in enumerate(files):
            req = AnalyzeRequest(job_id=f.stem, image_url=str(f), callback_url="http://local/cb", items=req_items)
            t = time.perf_counter()
            res = run_analysis(req, lambda u, f=f: f.read_bytes(), lambda u, b: None)
            dt = time.perf_counter() - t
            if k == 0:
                print(f"[{enc}] 첫 사진(모델 준비 포함) {dt:.2f}초")
            else:
                secs.append(dt)
                items.append(len(res.items))
        if secs:
            per_item = [s / max(n, 1) for s, n in zip(secs, items)]
            print(f"[{enc}] 사진 한 장 중앙값 {statistics.median(secs):.2f}초 (최대 {max(secs):.2f}), "
                  f"옷 한 벌 중앙값 {statistics.median(per_item):.2f}초, 사진당 옷 평균 {statistics.mean(items):.1f}벌")


if __name__ == "__main__":
    main()
