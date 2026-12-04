"""Stage2 reference choice, checked offline (no API): does the grey reference contain the anomaly itself (twin freak), and does the deviation table's own rule
(blue max |deviation| > grey-to-grey max -> anomalous) separate labelled from unlabelled candidate channels? Same candidates/windows as stage2_zs prepare.
  nearest     K nearest non-overlapping stretches (current Stage2)
  clean       nearest, skipping stretches that overlap a Stage1 interval (label-free)
  majority    K stretches at ranks 10,20,...,50 % of the non-overlapping stretches ordered by distance (the bulk, as Stage1's MuSc nearest-50 %)
  clean+maj   both
python stage2_reference_check.py"""
import sys; sys.argv = sys.argv[:1]+["eval"]
import json, numpy as np
from scipy.signal import fftconvolve
import stage2_zs as Z
from segment_pooling import runs


def ordered(x, lo, hi, bad):
    n = hi-lo; q = x[lo:hi]; c2 = np.r_[0, np.cumsum(x*x)]; ss = c2[n:]-c2[:-n]
    d = ss+np.dot(q, q)-2*fftconvolve(x, q[::-1], "valid"); d[max(0, lo-n+1):hi] = np.inf
    if bad is not None: cb = np.r_[0, np.cumsum(bad)]; d[(cb[n:]-cb[:-n]) > 0] = np.inf
    out = []
    for s in np.argsort(d, kind="stable"):
        if not np.isfinite(d[s]): break
        if all(abs(s-u) >= n for u in out): out.append(int(s))
    return out


def pick(o, mode):
    if mode in ("nearest", "clean"): return o[:Z.K]
    N = len(o); return [o[min(N-1, int(round(f*N)))] for f in (.1, .2, .3, .4, .5)]


MODES = ("nearest", "clean", "majority", "clean+maj"); R = {m: dict(tp=0, fp=0, fn=0, tn=0, contam=[]) for m in MODES}
for m in Z.MACHINES:
    r = Z.stage1(m); te = np.loadtxt(Z.DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(Z.DATA/"test_label"/f"{m}.txt", delimiter=",") > 0
    T = min(len(te), len(r["mask"])); mask = r["mask"][:T].astype(bool); gts = Z.gt_channel_map(m, T); Zc = r["Z"][:T]
    for i, (a, b) in enumerate(runs(mask), 1):
        a, b = int(a), int(b); pk = Zc[a:b].max(0); order = [int(c) for c in np.argsort(-pk, kind="stable") if te[:, c].std() > 1e-12]
        cand = sorted(([c for c in order if pk[c] >= Z.Z_IN][:Z.MAX_CH]) or order[:Z.MIN_CH]); cand = cand if len(cand) >= Z.MIN_CH else sorted(order[:Z.MIN_CH])
        lo, hi, *_ = Z.window(T, a, b); G = set().union(*[gts[t] for t in range(a, b) if y[t] and gts[t]] or [set()])
        for c in cand:
            x = te[:T, c]
            for mode in MODES:
                st = pick(ordered(x, lo, hi, mask if "clean" in mode else None), mode)
                if len(st) < 2: st = pick(ordered(x, lo, hi, None), mode)
                Rf = np.stack([x[s:s+hi-lo] for s in st]); dz, rmax = Z.deviation(x[lo:hi], Rf); call = np.abs(dz).max() > rmax; true = c in G
                k = "tp" if call and true else "fp" if call else "fn" if true else "tn"; R[mode][k] += 1
                R[mode]["contam"].append(float(np.mean([y[s:s+hi-lo].mean() for s in st])))
    print(m, {mo: (R[mo]["tp"], R[mo]["fp"], R[mo]["fn"]) for mo in MODES}, flush=True)
out = {}
for mo, v in R.items():
    p = v["tp"]/max(1, v["tp"]+v["fp"]); rc = v["tp"]/max(1, v["tp"]+v["fn"])
    out[mo] = dict(precision=round(p, 3), recall=round(rc, 3), f1=round(2*p*rc/max(1e-9, p+rc), 3), called=v["tp"]+v["fp"], n=sum(v[k] for k in ("tp", "fp", "fn", "tn")),
                   ref_label_frac=round(float(np.mean(v["contam"])), 3), refs_over_half_labelled=round(float(np.mean(np.array(v["contam"]) > .5)), 3))
print(json.dumps(out, indent=1)); (Z.HERE/"results/stage2_reference_check.json").write_text(json.dumps(out, indent=1))
