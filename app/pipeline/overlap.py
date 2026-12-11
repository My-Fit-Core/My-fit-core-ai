"""옷 겹침 검사: 다른 옷에 가려진 옷이 있으면 사진을 거절한다 (My-Fit-Core/My-fit-core-BE#11).

결정(사용자, 12/02): 옷 한 벌의 가려진 면적이 그 옷 크기의 reject_ratio(5%) 이상이면 거절한다.
여러 옷이 한 옷을 가리면 가려진 면적을 합집합으로 한 번만 센다.

YOLO 마스크는 보이는 픽셀만 덮는다. 옷 A가 옷 B 위에 있으면 두 마스크는 대부분 맞닿기만 한다.
그래서 마스크 교집합만 보면 가려진 면적을 적게 잡는다. 이 모듈은 옷마다 실루엣(fill)을 추정한다.
- fill_i = 마스크 i의 구멍을 메우고, 옷 크기에 비례한 커널로 닫힘 연산을 한 영역
- 볼록 껍질은 쓰지 않는다. 바지 다리 사이·소매와 몸판 사이 틈이 가려진 것으로 잡히기 때문이다.
- 다른 옷이 이 옷을 가로질러 덮으면 파인 곳이 넓어 닫힘 연산으로 메우지 못한다. 그래서 한 줄(가로·세로)의
  양쪽 끝이 이 옷이고 그 사이가 모두 다른 옷이면 그 사이도 fill에 넣는다(_bridges).
- hidden_i = (다른 옷 마스크의 합집합) ∩ fill_i, ratio_i = |hidden_i| / |fill_i|
ponytail: 옷의 모서리만 가린 옷(한쪽 끝에만 이 옷이 있음)은 닫힘 커널보다 넓으면 놓친다. 실제 사진으로 오거절·놓침을 측정해야 한다.
"""

import math
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "overlap.yaml"
_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
REJECT_RATIO: float = _config["reject_ratio"]
CLOSING_KERNEL_RATIO: float = _config["closing_kernel_ratio"]
WORK_MAX_SIDE: int = _config["work_max_side"]


def _box_count(mask: np.ndarray, k: int) -> np.ndarray:
    """k×k 창(가운데 정렬) 안의 True 개수. 창이 밖으로 나가면 밖은 False로 본다."""
    r = k // 2
    s = np.pad(mask.astype(np.int32), r).cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)))
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def _close(mask: np.ndarray, k: int) -> np.ndarray:
    """정사각형 커널 k의 닫힘 연산(팽창 → 침식). 입력은 가장자리에 k 이상 여백이 있어야 한다."""
    if k < 2:
        return mask
    dilated = _box_count(mask, k) > 0
    return _box_count(dilated, k) == k * k


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """테두리와 이어지지 않은 배경(구멍)을 메운다."""
    outside = np.zeros_like(mask)
    outside[0, :], outside[-1, :], outside[:, 0], outside[:, -1] = (
        ~mask[0, :],
        ~mask[-1, :],
        ~mask[:, 0],
        ~mask[:, -1],
    )
    while True:
        grown = outside.copy()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= ~mask
        if np.array_equal(grown, outside):
            return ~outside
        outside = grown


def _sweep(mask: np.ndarray, others: np.ndarray) -> np.ndarray:
    """왼쪽에서 오른쪽으로 훑는다. 바로 왼쪽까지 mask에서 다른 옷 픽셀로만 이어진 픽셀이면 True."""
    out = np.zeros_like(mask)
    for x in range(1, mask.shape[1]):
        out[:, x] = others[:, x] & (mask[:, x - 1] | out[:, x - 1])
    return out


def _bridges(mask: np.ndarray, others: np.ndarray) -> np.ndarray:
    """다른 옷이 이 옷을 가로질러 덮은 부분.

    가로(또는 세로) 한 줄에서 양쪽 끝이 이 옷이고, 그 사이가 모두 다른 옷 픽셀이면 가려진 것으로 본다.
    바지 다리 사이처럼 사이에 바닥(배경)이 한 픽셀이라도 있으면 가려진 것으로 보지 않는다.
    """
    o = others & ~mask
    left = _sweep(mask, o)
    right = _sweep(mask[:, ::-1], o[:, ::-1])[:, ::-1]
    top = _sweep(mask.T, o.T).T
    bottom = _sweep(mask.T[:, ::-1], o.T[:, ::-1])[:, ::-1].T
    return (left & right) | (top & bottom)


def silhouette(
    mask: np.ndarray,
    others: np.ndarray | None = None,
    kernel_ratio: float = CLOSING_KERNEL_RATIO,
) -> np.ndarray:
    """보이는 마스크에서 가려진 부분까지 포함한 실루엣(fill)을 추정한다. 배열은 가장자리에 여백이 있어야 한다.

    1) 옷 크기에 비례한 커널로 닫힘 연산을 해 좁게 파인 곳을 메운다.
    2) others(다른 옷 마스크의 합집합)를 주면, 다른 옷이 이 옷을 가로질러 덮은 부분을 더한다.
    3) 구멍을 메운다(옷 안쪽에 놓인 다른 옷).
    """
    k = max(1, round(kernel_ratio * math.sqrt(mask.sum())))
    k |= 1  # 가운데 정렬을 위해 홀수
    fill = _close(mask, k) | mask
    if others is not None:
        fill |= _bridges(fill, others)
    return _fill_holes(fill)


def occlusion(
    masks: list[np.ndarray],
    kernel_ratio: float = CLOSING_KERNEL_RATIO,
    work_max_side: int = WORK_MAX_SIDE,
) -> list[tuple[float, list[int]]]:
    """옷마다 (가려진 비율, 가린 옷 인덱스 목록)을 돌려준다. masks는 모두 같은 크기의 bool 배열."""
    if not masks:
        return []
    h, w = masks[0].shape
    step = max(1, math.ceil(max(h, w) / work_max_side))
    small = [np.asarray(m, dtype=bool)[::step, ::step] for m in masks]
    # 닫힘 연산이 사진 끝에서 깎이지 않게 여백을 둔다(사진 밖은 비어 있다고 본다)
    pad = max(1, round(kernel_ratio * math.sqrt(small[0].size))) + 2
    small = [np.pad(m, pad) for m in small]
    out = []
    for i, m in enumerate(small):
        if not m.any():
            out.append((0.0, []))
            continue
        others = [j for j in range(len(small)) if j != i]
        union = np.zeros_like(m)
        for j in others:
            union |= small[j]
        fill = silhouette(m, union, kernel_ratio)
        hidden = np.zeros_like(fill)
        by = []
        for j in others:
            part = small[j] & fill
            if part.any():
                hidden |= part
                by.append(j)
        out.append((float(hidden.sum() / fill.sum()), by))
    return out
