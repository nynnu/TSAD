"""TSB-AD's OWN metric code (TSB_AD.evaluation.metrics.get_metrics, pred=None -> oracle thresholds as in the benchmark) on our zero-shot scores for the 20
TSB-AD-M-Eva SMD files, so the numbers sit in the same table as Time-RCD / VETime (Affiliation-F, Standard-F1, PA-F1, Event-based-F1, R-based-F1, AUC-PR, VUS-PR).
Usage: python tsbad_official_metrics.py"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from TSB_AD.evaluation.metrics import get_metrics
HERE = Path(__file__).resolve().parent
z = np.load(HERE/"results/resid_dino_20261125/tsbad_scores.npz"); EVA = [i for i in range(1, 23) if i not in (6, 16)]; res = {}
from testonly_stage1 import baseline_testonly
import tsbad_smd_eval as E
for name in ("dino", "r0", "IForest"):
    rows = []
    for i in EVA:
        y = z[f"y_{i}"].astype(int)
        if name == "IForest": m, off = E.MAP[i]; s = np.asarray(baseline_testonly("SMD", m, "IForest"), float)[off:off+len(y)]
        else: s = z[f"{name}_{i}"]
        rows.append(get_metrics(s, y, slidingWindow=100)); print(name, i, {k: round(float(v), 3) for k, v in rows[-1].items()}, flush=True)
    res[name] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    print("==", name, res[name], flush=True)
json.dump(res, open(HERE/"results/resid_dino_20261125/tsbad_official.json", "w"), indent=1)
