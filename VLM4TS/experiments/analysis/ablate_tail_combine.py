"""Where does the gain of the pvalue_bh_v2 score come from? 2 x 2 ablation on stored branch scores, declared before the numbers (11-30).
  tail     log : zs(log1p Mahalanobis) + zs(log1p 3rd channel)  (current)   |  cbrt : zs(cbrt Mahalanobis) + zs(raw 3rd channel)  (v2)
  combine  rank: moving mean of rk(A) + rk(B)  (current)                    |  z    : robust z of moving-mean A + robust z of moving-mean B (equal weights)
Same adaptive window w for every cell (median Stage1 incident length on the log A). Metrics: oracle Standard-F1, VUS-PR (TSB-AD get_metrics) and label-free
decision layer Standard-F1 / interval F1. SMD = TSB-AD-M Eva-20, ASD = 12 machines. Usage: python ablate_tail_combine.py"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
import reference_reliability as RR
from pvalue_bh_v2 import rz
from pvalue_bh_threshold import dl
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from threshold_experiment import evaluate
OUT = HERE/"results/resid_dino_20261125"; LOG = dict(np.load(OUT/"final_scores.npz")); CB = dict(np.load(OUT/"final_scores_cbrt.npz"))
rows = []
for ds, m, off, n in RR.items():
    y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int); k = f"{ds}|{m}"; T = min(len(y), len(LOG[f"{k}|A"])); y = y[:T]
    L = [e["end"]-e["start"] for e in decide_incidents(LOG[f"{k}|A"])]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1; sl = slice(off, off+n) if n else slice(0, T); yy = y[sl]; r = {}
    for tn, S in (("log", LOG), ("cbrt", CB)):
        A, B = S[f"{k}|A"][:T], S[f"{k}|B"][:T]
        for cn, s in (("rank", uniform_filter1d(RR.rk(A)+RR.rk(B), w)), ("z", rz(uniform_filter1d(A, w))+rz(uniform_filter1d(B, w)))):
            s = s[sl]; g = get_metrics(s, yy, slidingWindow=100); pr = dl(s); e = evaluate(pr, yy.astype(bool))
            r[f"{tn}+{cn}"] = dict(std_f1=float(g["Standard-F1"]), vus_pr=float(g["VUS-PR"]), lf_std_f1=float(get_metrics_pred(s, yy, pr.astype(int), slidingWindow=100)["Standard-F1"]), lf_int_f1=float(e["int_f1"]))
    rows.append(dict(ds=ds, m=m, r=r)); print(ds, m, {c: (round(v["std_f1"], 3), round(v["vus_pr"], 3)) for c, v in r.items()}, flush=True)
out = {ds: {c: {f: round(float(np.mean([x["r"][c][f] for x in rows if x["ds"] == ds])), 4) for f in rows[0]["r"][c]} for c in rows[0]["r"]} for ds in ("SMD", "ASD")}
out["per_machine"] = rows; print(json.dumps({k: v for k, v in out.items() if k != "per_machine"}, indent=1))
json.dump(out, open(OUT/"ablate_tail_combine.json", "w"), indent=1)
