"""Time-RCD (zero-shot foundation model) under TSB-AD's own metric code on the same files as ours: SMD TSB-AD-M-Eva 20 and ASD 12. Scores are the cached
channel-wise runs of the univariate checkpoint (zeroshot_sota_timercd.py; the multivariate checkpoint is not cached), aggregated over channels by max and by mean.
The SMD rows can be checked against Time-RCD's own published SMD number (Standard-F1 0.449, VUS-PR 0.370, multivariate checkpoint). Usage: python timercd_official.py"""
import torch  # noqa: F401
import sys, json, glob, numpy as np, pandas as pd
from pathlib import Path
from TSB_AD.evaluation.metrics import get_metrics
HERE = Path(__file__).resolve().parent; sys.argv = sys.argv[:1]
import tsbad_smd_eval as E
C = HERE/"results/testonly_20261124/cache"; res = {}
def agg(a): a = np.nan_to_num(np.asarray(a, float)); return {"max": a.max(1), "mean": a.mean(1)}
rows = {}
for i, (m, off) in E.MAP.items():
    if i in (6, 16): continue
    y = pd.read_csv(glob.glob(str(E.TS/f"*_SMD_id_{i}_*.csv"))[0]).iloc[:, -1].to_numpy().astype(int); n = len(y); a = np.load(C/f"SMD_{m}_timercd.npy")
    for k, s in agg(a).items():
        s = s[off:off+n]; s = np.r_[s, np.full(n-len(s), s.min())] if len(s) < n else s; rows.setdefault(f"SMD Eva-20 | Time-RCD channel-wise {k}", []).append(get_metrics(s, y, slidingWindow=100))
    print("SMD", i, flush=True)
for f in sorted((E.D.parent/"ASD"/"test").glob("*.txt")):
    m = f.stem; a = np.load(C/f"ASD_{m}_timercd.npy"); y = np.loadtxt(E.D.parent/"ASD"/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int)[:len(a)]
    for k, s in agg(a).items(): rows.setdefault(f"ASD | Time-RCD channel-wise {k}", []).append(get_metrics(s[:len(y)], y, slidingWindow=100))
    print("ASD", m, flush=True)
for n, v in rows.items(): res[n] = {k: round(float(np.mean([r[k] for r in v])), 4) for k in v[0]}; print("==", n, {k: res[n][k] for k in ("Standard-F1", "VUS-PR", "AUC-PR", "Affiliation-F")})
json.dump(res, open(HERE/"results/resid_dino_20261125/timercd_official.json", "w"), indent=1)
