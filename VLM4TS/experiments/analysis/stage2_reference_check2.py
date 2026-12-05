"""Stage2 reference choice, THRESHOLD-FREE (no API). stage2_reference_check.py scored a fixed rule (max|dev| > grey-to-grey max), whose F1 rose mostly
because looser references fire the rule more often. Here every reference choice is scored by how well its deviation evidence RANKS labelled above
unlabelled candidate channels (AUC, pooled and per interval), next to Stage1's own channel score (peak Z_c), which the evidence must beat to be worth showing.
Reference choices (all label-free):
  nearest    K=5 nearest non-overlapping stretches (the 12-04 English run)
  clean      nearest, skipping stretches that touch a Stage1 interval (the 12-04 clean run)
  majority   5 stretches at distance ranks 10..50 % (the bulk, as Stage1's MuSc nearest-50 %)
  nearest10  K=10 nearest: the median over references tolerates up to 4 twins of a recurring fault
  spread     5 nearest, at least 5 window lengths apart from each other: twins of one long episode cannot fill the reference
  clean+spread
Scores per candidate channel: dev_in = max |deviation| inside the Stage1 interval; ratio_in = dev_in / grey-to-grey max.
python stage2_reference_check2.py"""
import sys; sys.argv = sys.argv[:1]+["eval"]
import json, numpy as np
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score
import stage2_zs as Z
from segment_pooling import runs


def ordered(x, lo, hi, bad, gap=1):
    n = hi-lo; q = x[lo:hi]; c2 = np.r_[0, np.cumsum(x*x)]; ss = c2[n:]-c2[:-n]
    d = ss+np.dot(q, q)-2*fftconvolve(x, q[::-1], "valid"); d[max(0, lo-n+1):hi] = np.inf
    if bad is not None: cb = np.r_[0, np.cumsum(bad)]; d[(cb[n:]-cb[:-n]) > 0] = np.inf
    out = []
    for s in np.argsort(d, kind="stable"):
        if not np.isfinite(d[s]): break
        if all(abs(s-u) >= gap*n for u in out): out.append(int(s))
    return out


def refs(x, lo, hi, mask, mode):
    bad = mask if "clean" in mode else None; gap = 5 if "spread" in mode else 1
    o = ordered(x, lo, hi, bad, gap)
    if len(o) < 2: o = ordered(x, lo, hi, None, 1)
    if mode == "majority": N = len(o); return [o[min(N-1, int(round(f*N)))] for f in (.1, .2, .3, .4, .5)]
    return o[:10 if mode == "nearest10" else Z.K]


MODES = ("nearest", "clean", "majority", "nearest10", "spread", "clean+spread")
rows = []
for m in Z.MACHINES:
    r = Z.stage1(m); te = np.loadtxt(Z.DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(Z.DATA/"test_label"/f"{m}.txt", delimiter=",") > 0
    T = min(len(te), len(r["mask"])); mask = r["mask"][:T].astype(bool); gts = Z.gt_channel_map(m, T); Zc = r["Z"][:T]
    for i, (a, b) in enumerate(runs(mask), 1):
        a, b = int(a), int(b); pk = Zc[a:b].max(0); order = [int(c) for c in np.argsort(-pk, kind="stable") if te[:, c].std() > 1e-12]
        cand = sorted(([c for c in order if pk[c] >= Z.Z_IN][:Z.MAX_CH]) or order[:Z.MIN_CH]); cand = cand if len(cand) >= Z.MIN_CH else sorted(order[:Z.MIN_CH])
        lo, hi, *_ = Z.window(T, a, b); G = set().union(*[gts[t] for t in range(a, b) if y[t] and gts[t]] or [set()])
        for c in cand:
            x = te[:T, c]; row = dict(m=m, iv=i, c=c, y=int(c in G), z=float(pk[c]))
            for mode in MODES:
                st = refs(x, lo, hi, mask, mode); Rf = np.stack([x[s:s+hi-lo] for s in st]); dz, rmax = Z.deviation(x[lo:hi], Rf)
                din = float(np.abs(dz[a-lo:b-lo]).max()); row[f"{mode}|dev_in"] = din; row[f"{mode}|ratio_in"] = din/max(rmax, 1e-9)
                row[f"{mode}|contam"] = float(np.mean([y[s:s+hi-lo].mean() for s in st]))
            rows.append(row)
    print(m, len(rows), flush=True)


def aucs(key):
    yy = np.array([r["y"] for r in rows]); s = np.array([r[key] for r in rows]); pooled = roc_auc_score(yy, s); per = []
    for g in {(r["m"], r["iv"]) for r in rows}:
        R = [r for r in rows if (r["m"], r["iv"]) == g]; yg = [r["y"] for r in R]
        if 0 < sum(yg) < len(yg): per.append(roc_auc_score(yg, [r[key] for r in R]))
    return round(pooled, 3), round(float(np.mean(per)), 3), len(per)


out = {"n_candidates": len(rows), "positive_rate": round(float(np.mean([r["y"] for r in rows])), 3), "Stage1 peak Z_c": aucs("z")}
for mode in MODES:
    out[mode] = {"dev_in (pooled AUC, per-interval AUC, n)": aucs(f"{mode}|dev_in"), "ratio_in": aucs(f"{mode}|ratio_in"),
                 "ref label frac": round(float(np.mean([r[f"{mode}|contam"] for r in rows])), 3)}
print(json.dumps(out, indent=1)); (Z.HERE/"results/stage2_reference_check2.json").write_text(json.dumps(out, indent=1))
json.dump(rows, open(Z.HERE/"results/stage2_reference_check2_rows.json", "w"))
