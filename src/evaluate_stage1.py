"""Evaluate the 20 SMD segments and ASD test split with TSB-AD."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from stage1 import DATA, OUT

MAP = {
    1: ("machine-1-2", 0),
    2: ("machine-3-6", 0),
    3: ("machine-2-3", 0),
    4: ("machine-3-7", 0),
    5: ("machine-3-8", 0),
    6: ("machine-2-9", 0),
    7: ("machine-2-1", 0),
    8: ("machine-1-3", 2500),
    9: ("machine-1-7", 0),
    10: ("machine-3-4", 0),
    11: ("machine-3-2", 1000),
    12: ("machine-3-9", 0),
    13: ("machine-2-2", 0),
    14: ("machine-2-6", 0),
    15: ("machine-3-1", 0),
    16: ("machine-1-1", 0),
    17: ("machine-1-5", 0),
    18: ("machine-3-11", 0),
    19: ("machine-2-7", 0),
    20: ("machine-2-8", 0),
    21: ("machine-1-4", 2500),
    22: ("machine-3-10", 0),
}


def cohort(ds, tsb):
    if ds == "ASD":
        for path in sorted((DATA / ds / "test").glob("*.txt")):
            yield path.stem, slice(None)
    else:
        for i, (m, off) in MAP.items():
            if i in (6, 16):
                continue
            [file] = tsb.glob(f"*_SMD_id_{i}_*.csv")
            with file.open(newline="") as f:
                reader = csv.reader(f)
                next(reader)
                n = sum(1 for row in reader if row)
            yield m, slice(off, off + n)


def main():
    from TSB_AD.evaluation.metrics import get_metrics

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["SMD", "ASD"])
    p.add_argument("--tsb", type=Path, default=DATA / "TSB-AD-M")
    args = p.parse_args()
    ds = args.dataset
    rows = []
    for m, sl in cohort(ds, args.tsb):
        score = np.load(OUT / "stage1" / ds / f"{m}.npz")["S"]
        label = (
            np.loadtxt(DATA / ds / "test_label" / f"{m}.txt", delimiter=",")
            .ravel()
            .astype(int)
        )
        rows.append(get_metrics(score[sl], label[: len(score)][sl], slidingWindow=100))
    if not rows:
        p.error("No test files found")
    result = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    print(json.dumps(result, indent=2))
    (OUT / f"{ds}_metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
