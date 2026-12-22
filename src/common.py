"""Shared SMD evaluation cohort and channel metrics."""

import numpy as np
from PIL import ImageFont

import stage1 as detector

HERE = detector.OUT
DATA = detector.DATA / "SMD"
FLOOR = 0.01
FONT = ImageFont.load_default(size=13)
SMALL = ImageFont.load_default(size=11)
MACHINES = [
    "machine-1-1",
    "machine-1-2",
    "machine-1-3",
    "machine-1-4",
    "machine-1-5",
    "machine-1-6",
    "machine-1-7",
    "machine-1-8",
    "machine-2-2",
    "machine-2-5",
    "machine-2-7",
    "machine-2-9",
    "machine-3-1",
    "machine-3-2",
    "machine-3-3",
    "machine-3-5",
    "machine-3-8",
]


def stage1(m):
    path = HERE / "stage1" / "SMD" / f"{m}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run stage1.py or restore the published predictions."
        )
    return dict(np.load(path))


def windows():
    for m in MACHINES:
        for i, (a, b) in enumerate(detector.segments(stage1(m)["mask"]), 1):
            yield dict(entity=m, interval=i, start=a, end=b)


def blocks(v, ref, step):
    """Downsample by blocks of `step` ticks, keeping in each block the tick farthest from the reference median (a spike survives)."""
    return np.array(
        [
            v[k : k + step][np.argmax(np.abs(v[k : k + step] - ref[k : k + step]))]
            for k in range(0, len(v), step)
        ]
    )


def gt_channel_map(e, T):
    g = [None] * T
    for line in open(DATA / "interpretation_label" / f"{e}.txt"):
        rg, cs = line.strip().split(":")
        a, b = map(int, rg.split("-"))
        chs = {int(c) - 1 for c in cs.split(",")}
        for t in range(a, min(b, T - 1) + 1):
            g[t] = chs
    return g


def hit(order, gt, p):
    k = min(int(p / 100 * len(gt)), len(order))
    return len(set(order[:k]) & gt) / len(gt)


def ndcg5(order, gt):
    return sum(1 / np.log2(i + 2) for i, c in enumerate(order[:5]) if c in gt) / sum(
        1 / np.log2(i + 2) for i in range(min(5, len(gt)))
    )
