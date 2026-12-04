"""All TSB-AD official metrics (get_metrics, slidingWindow 100, oracle-threshold F1s as TSB-AD) for the CONFIRMED Stage1 (cube root + z) on SMD Eva-20 and ASD,
to sit in the same table as timercd_official.json / tsbad_official.json.  python confirmed_official.py"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d as mm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
from level_mutual import RR, rz, decide_incidents, LOG, CB, OUT
from TSB_AD.evaluation.metrics import get_metrics
R = {"SMD": [], "ASD": []}
for ds, m, off, n in RR.items():
    k = f"{ds}|{m}"; A, B = CB[f"{k}|A"], CB[f"{k}|B"]; T = len(A); y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int)[:T]
    Ls = [e["end"]-e["start"] for e in decide_incidents(LOG[f"{k}|A"])]; w = int(np.clip(np.median(Ls) if Ls else 51, 15, 201)) | 1
    s = rz(mm(A, w))+rz(mm(B, w)); sl = slice(off, off+n) if n else slice(0, T); R[ds].append(get_metrics(s[sl], y[sl], slidingWindow=100)); print(ds, m, flush=True)
out = {f"{ds} | confirmed Stage1 (cube root + z)": {k: round(float(np.mean([r[k] for r in v])), 4) for k in v[0]} for ds, v in R.items()}
print(json.dumps(out, indent=1)); (OUT/"confirmed_official.json").write_text(json.dumps(out, indent=1))
