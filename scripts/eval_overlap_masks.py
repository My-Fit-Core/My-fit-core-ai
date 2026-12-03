"""저장한 마스크로 사진마다 가장 큰 가려진 비율을 출력한다(옷 겹침 거절의 오거절률 측정용).

입력: 폴더 안의 사진별 .npz 파일. 키 "masks"에 (옷 수, 높이, 너비) bool 배열을 담는다.
  예: np.savez_compressed("out/photo01.npz", masks=np.stack([r.mask for r in regions]))
출력: 사진마다 "파일명<TAB>최대 비율<TAB>거절 여부", 마지막 줄에 거절 비율.
겹치지 않게 찍은 사진으로 돌리면 거절 비율이 오거절률이다. 입은 사진은 검사 대상이 아니므로 넣지 않는다.

사용: python scripts/eval_overlap_masks.py <npz 폴더> [--threshold 0.05]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import overlap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--threshold", type=float, default=overlap.REJECT_RATIO)
    args = ap.parse_args()

    files = sorted(args.folder.glob("*.npz"))
    if not files:
        sys.exit(f"npz 파일 없음: {args.folder}")
    rejected = 0
    for f in files:
        masks = list(np.load(f)["masks"].astype(bool))
        worst = max((r for r, _ in overlap.occlusion(masks)), default=0.0)
        reject = worst >= args.threshold
        rejected += reject
        print(f"{f.name}\t{worst:.3f}\t{'reject' if reject else 'pass'}")
    print(
        f"rejected {rejected}/{len(files)} = {rejected / len(files):.1%} (threshold {args.threshold})"
    )


if __name__ == "__main__":
    main()
