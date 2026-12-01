"""Pool the evidence inside the data's own segments instead of a fixed moving-mean window. Declared before the numbers (11-30).
Diagnosis (diagnose_final_score.py, confirmed score at the oracle threshold): of the SMD F1 that is fixable, 0.167 sits in uncovered ticks of HIT events,
0.073 in overshoot next to events, 0.078 in missed events (median 5 ticks) and 0.089 in false intervals (13.7k of 17.9k false ticks in 2 files).
The mean z already rises one event length BEFORE the onset and decays slowly after the end: a centred moving mean spreads every event by w/2 on both sides
and dilutes events that are shorter or longer than w. Range, not discrimination, is the main error.
Principle: an anomaly is a segment whose evidence level differs from the rest; estimate the segments, then pool the evidence inside each one
(piecewise-constant mean-shift model, optimal partitioning with a BIC penalty; Yao 1988, Jackson et al. 2005, Killick et al. 2012).
  units    14-tick columns (the resolution of the DINOv2 evidence): y_j = mean of z = rz(A) + rz(B) (cube-root branches, unsmoothed) over column j
  noise    neighbouring columns are correlated (lag-1 acf ~0.7), so the variance is the LONG-RUN variance by batch means: blocks of 16 columns
           (= one rendered 224-tick window), sigma_LR^2 = 16 * robust variance of block means (IQR / 1.349)
  segments minimise sum_seg SSE / sigma_LR^2 + 2 log n per segment (BIC), exact by dynamic programming
  score    every tick gets the mean evidence of its segment. No window, no clip, no decision-layer constant.
Compared: confirmed final (adaptive moving mean). Metrics: oracle Standard-F1 / VUS-PR, label-free decision layer Standard-F1 / interval F1, and the
same error anatomy (F1 if each source alone were fixed) to see whether the range errors shrink. Usage: python segment_pooling.py"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d as mm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
import reference_reliability as RR
from pvalue_bh_v2 import rz
from pvalue_bh_threshold import dl
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from threshold_experiment import evaluate
OUT = HERE/"results/resid_dino_20261125"; LOG = dict(np.load(OUT/"final_scores.npz")); CB = dict(np.load(OUT/"final_scores_cbrt.npz")); COL, BLK = 14, 16


def segments(y):
    n = len(y); b = n//BLK; bm = y[:b*BLK].reshape(b, BLK).mean(1); s2 = BLK*max((np.quantile(bm, .75)-np.quantile(bm, .25))/1.349, 1e-9)**2; beta = 2*np.log(n)
    c1 = np.r_[0, np.cumsum(y)]; c2 = np.r_[0, np.cumsum(y*y)]; F = np.full(n+1, np.inf); F[0] = -beta; last = np.zeros(n+1, int)
    for t in range(1, n+1):
        s = np.arange(t); L = t-s; v = F[s]+((c2[t]-c2[s])-(c1[t]-c1[s])**2/L)/s2+beta; j = int(np.argmin(v)); F[t], last[t] = v[j], j
    cuts = []; t = n
    while t > 0: cuts.append((last[t], t)); t = last[t]
    return cuts[::-1]


def pooled(z):
    T = len(z); n = int(np.ceil(T/COL)); y = np.array([z[j*COL:(j+1)*COL].mean() for j in range(n)]); out = np.zeros(T); segs = segments(y)
    for a, b in segs: out[a*COL:b*COL] = y[a:b].mean()
    return out[:T], len(segs)


def runs(b): d = np.diff(np.r_[0, b.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def f1(k, y): tp = (k & y).sum(); return 2*tp/max(k.sum()+y.sum(), 1)


def anatomy(s, y):
    best, k = -1, None
    for t in np.unique(np.quantile(s, np.linspace(.5, .999, 400))):
        kk = s >= t; f = f1(kk, y)
        if f > best: best, k = f, kk
    ev = runs(y); P = runs(k); false = np.zeros(len(s), bool)
    for p, q in P:
        if not any(p < e1 and q > e0 for e0, e1 in ev): false[p:q] = True
    over = k & ~y & ~false; under = np.zeros(len(s), bool); miss = np.zeros(len(s), bool)
    for e0, e1 in ev:
        if k[e0:e1].any(): under[e0:e1] = ~k[e0:e1]
        else: miss[e0:e1] = True
    return dict(false=f1(k & ~false, y)-best, over=f1(k & ~over, y)-best, under=f1(k | under, y)-best, miss=f1(k | miss, y)-best)


if __name__ == "__main__":
    rows = []
    for ds, m, off, n in RR.items():
        k = f"{ds}|{m}"; A, B = CB[f"{k}|A"], CB[f"{k}|B"]; T = len(A); y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int)[:T]
        L = [e["end"]-e["start"] for e in decide_incidents(LOG[f"{k}|A"])]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
        seg, nseg = pooled(rz(A)+rz(B))
        V = {"moving mean (final)": rz(mm(A, w))+rz(mm(B, w)), "segment pooling": seg}; sl = slice(off, off+n) if n else slice(0, T); yy = y[sl]; res = {}
        for name, s in V.items():
            s = s[sl]; g = get_metrics(s, yy, slidingWindow=100); pr = dl(s); e = evaluate(pr, yy.astype(bool))
            res[name] = dict(std_f1=float(g["Standard-F1"]), vus_pr=float(g["VUS-PR"]), lf_std_f1=float(get_metrics_pred(s, yy, pr.astype(int), slidingWindow=100)["Standard-F1"]), lf_int_f1=float(e["int_f1"])) | {f"fix_{a}": float(b) for a, b in anatomy(s, yy.astype(bool)).items()}
        rows.append(dict(ds=ds, m=m, segments=nseg, res=res))
        print(ds, m, "segments", nseg, {a: (round(b["std_f1"], 3), round(b["vus_pr"], 3), round(b["lf_int_f1"], 3)) for a, b in res.items()}, flush=True)
    out = {ds: {v: {f: round(float(np.mean([x["res"][v][f] for x in rows if x["ds"] == ds])), 4) for f in rows[0]["res"][v]} for v in rows[0]["res"]} for ds in ("SMD", "ASD")}
    out["per_machine"] = rows; print(json.dumps({a: b for a, b in out.items() if a != "per_machine"}, indent=1))
    json.dump(out, open(OUT/"segment_pooling.json", "w"), indent=1)
