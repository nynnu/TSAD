"""Label-free alarms from the test series itself: empirical-null p-values + Benjamini-Hochberg. Declared before the numbers (11-27).
Score: the final zero-shot DINOv2 Stage1 (rk(UZ) + rk(MuSc50), moving mean over the machine's adaptive window), as reference_reliability.py.
Rule (no parameter fitted, q fixed by convention):
  null    the bulk of the test ticks is normal -> null centre = median, null scale = IQR / 1.349 (valid while < 25 % of ticks are anomalous).
          The moving mean averages w ticks, so the null of the smoothed score is close to Gaussian (CLT).
  p       one-sided p_t = 1 - Phi((s_t - median) / scale)
  alarms  BH at q = 0.05 (main), 0.01 and 0.10 as sensitivity. BH controls FDR under positive dependence (PRDS), which smoothed scores satisfy.
Compared on the SAME score: decision layer (mu + 1.28 / 2.33 sigma, current), mean + 3 sigma (Time-RCD / VETime code), oracle Standard-F1 (ceiling).
Metrics: TSB-AD get_metrics_pred (Standard-F1, Affiliation-F, Event-based-F1) and VLM4TS-style tick / interval F1, event recall, alarm share.
SMD = TSB-AD-M Eva-20 files, ASD = 12 machines. Usage: python pvalue_bh_threshold.py"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from scipy.stats import norm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
import reference_reliability as RR
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from threshold_experiment import evaluate
CACHE = HERE/"results/resid_dino_20261125/final_scores.npz"


def bh(s, q):
    med = np.median(s); sc = max((np.quantile(s, .75)-np.quantile(s, .25))/1.349, 1e-12); p = norm.sf((s-med)/sc)
    ps = np.sort(p); k = np.nonzero(ps <= q*np.arange(1, len(p)+1)/len(p))[0]
    return p <= ps[k[-1]] if len(k) else np.zeros(len(s), bool)


def dl(s):
    k = np.zeros(len(s), bool)
    for e in decide_incidents(s): k[e["start"]:e["end"]] = True
    return k


if __name__ == "__main__":
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}; rows = []
    for ds, m, off, n in RR.items():
        te = np.loadtxt(RR.MV/ds/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int); T = min(len(te), len(y)); te, y = te[:T], y[:T]
        if f"{ds}|{m}|S" not in cache:
            A = RR.score_A(ds, m, te); B, _ = RR.score_B(ds, m, T); L = [e["end"]-e["start"] for e in decide_incidents(A)]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
            cache |= {f"{ds}|{m}|A": A, f"{ds}|{m}|B": B, f"{ds}|{m}|S": uniform_filter1d(RR.rk(A)+RR.rk(B), w)}; np.savez(CACHE, **cache)
        sl = slice(off, off+n) if n else slice(0, T); s, yy = cache[f"{ds}|{m}|S"][sl], y[sl]
        rules = {"decision layer": dl(s), "mean+3sigma": s > s.mean()+3*s.std(), "BH q=0.01": bh(s, .01), "BH q=0.05": bh(s, .05), "BH q=0.10": bh(s, .10)}
        r = {"oracle Standard-F1": float(get_metrics(s, yy, slidingWindow=100)["Standard-F1"])}
        for k, pr in rules.items():
            g = get_metrics_pred(s, yy, pr.astype(int), slidingWindow=100); e = evaluate(pr, yy.astype(bool))
            r[k] = dict(std_f1=float(g["Standard-F1"]), aff_f=float(g["Affiliation-F"]), event_f1=float(g["Event-based-F1"]), tick_f1=float(e["tick_f1"]), int_f1=float(e["int_f1"]), ev_r=float(e["ev_r"]), alarm=float(pr.mean()))
        rows.append(dict(ds=ds, m=m, true_share=float(yy.mean()), r=r))
        print(ds, m, "oracle %.3f" % r["oracle Standard-F1"], {k: (round(v["std_f1"], 3), round(v["int_f1"], 3), round(v["alarm"], 3)) for k, v in r.items() if k != "oracle Standard-F1"}, flush=True)
    out = {}
    for ds in ("SMD", "ASD"):
        R = [x["r"] for x in rows if x["ds"] == ds]; out[ds] = {"oracle Standard-F1": round(float(np.mean([x["oracle Standard-F1"] for x in R])), 4)}
        out[ds] |= {k: {f: round(float(np.mean([x[k][f] for x in R])), 4) for f in R[0][k]} for k in R[0] if k != "oracle Standard-F1"}
    out["per_machine"] = rows; print(json.dumps({k: v for k, v in out.items() if k != "per_machine"}, indent=1))
    json.dump(out, open(HERE/"results/resid_dino_20261125/pvalue_bh_threshold.json", "w"), indent=1, default=float)
