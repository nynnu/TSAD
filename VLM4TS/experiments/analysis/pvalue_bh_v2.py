"""Label-free alarms, redesign after pvalue_bh_threshold.py selected nothing (11-27). Why it failed: the final score is a sum of two ranks (max 2) and both branch
scores pass through log1p, so the highest tick sits at robust z ~2.5-3.4, while BH over ~25,000 correlated ticks needs z > 4.6. Fixes, declared before the new numbers:
  1 tail kept     Mahalanobis enters as its cube root (Wilson-Hilferty: a chi-square-like distance becomes ~Gaussian with its tail intact) instead of log1p;
                  the 3rd-channel term enters raw (clipped at 20 as before). Same branches A (head score) and B (MuSc50) otherwise.
  2 block tests   test non-overlapping blocks of the machine's adaptive window w (median Stage1 incident length, the same w as the moving mean), not ticks:
                  neighbouring ticks carry the same evidence. Block statistic = mean of the branch statistic over the block (matched filter).
  3 null          per branch, the bulk of the blocks is normal: z = (block mean - median) / (IQR / 1.349).
  4 combine       weighted Stouffer of the two branch z with the reliability weights sqrt(r) / (1 - r) of reference_reliability.py (equal weights as a check),
                  re-standardised by the same robust null (A and B are correlated). p = 1 - Phi(z), BH at q = 0.05 (0.01, 0.10 as sensitivity).
Ranking check: tick score = the same Stouffer on the moving-mean branch statistics; its oracle Standard-F1 / VUS-PR next to the current final score.
Protocol: first `python pvalue_bh_v2.py tune` on the 2 TSB-AD-M-Tuning SMD files (id 6, 16) only to see the rule does not degenerate; nothing is chosen there.
Then `python pvalue_bh_v2.py` on Eva-20 + ASD 12."""
import torch  # noqa: F401
import sys, json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from scipy.stats import norm
TUNE = len(sys.argv) > 1 and sys.argv[1] == "tune"; HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
import reference_reliability as RR
from pvalue_bh_threshold import dl
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from threshold_experiment import evaluate
OUT = HERE/"results/resid_dino_20261125"; CACHE = OUT/"final_scores_cbrt.npz"; OLD = OUT/"final_scores.npz"
REL = {(r["ds"], r["m"]): (r["rA"], r["rB"]) for r in json.load(open(OUT/"reference_reliability.json"))["per_machine"]}
snr = lambda r: np.sqrt(r)/(1-min(r, .999))


def rz(v): v = np.asarray(v, float); return (v-np.median(v))/max((np.quantile(v, .75)-np.quantile(v, .25))/1.349, 1e-12)


def blocks(t, w): nb = int(np.ceil(len(t)/w)); return np.array([t[i*w:(i+1)*w].mean() for i in range(nb)])


def bh(z, q):
    p = norm.sf(z); ps = np.sort(p); k = np.nonzero(ps <= q*np.arange(1, len(p)+1)/len(p))[0]; return p <= ps[k[-1]] if len(k) else np.zeros(len(p), bool)


def items():
    if TUNE:
        for i in (6, 16):
            m, off = RR.E.MAP[i]; yield "SMD", m, off, len(pd.read_csv(glob.glob(str(RR.E.TS/f"*_SMD_id_{i}_*.csv"))[0]).iloc[:, -1])
    else: yield from RR.items()


if __name__ == "__main__":
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}; old = dict(np.load(OLD)); rows = []
    for ds, m, off, n in items():
        te = np.loadtxt(RR.MV/ds/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int); T = min(len(te), len(y)); te, y = te[:T], y[:T]
        key = f"{ds}|{m}"
        if f"{key}|A" not in cache:
            cache[f"{key}|A"] = RR.score_A(ds, m, te, f=np.cbrt); cache[f"{key}|B"] = RR.score_B(ds, m, T, f=np.cbrt)[0]; np.savez(CACHE, **cache)
        A0 = old.get(f"{key}|A", None); A0 = RR.score_A(ds, m, te) if A0 is None else A0
        L = [e["end"]-e["start"] for e in decide_incidents(A0)]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
        if (ds, m) in REL: rA, rB = REL[(ds, m)]
        else: rA = RR.split_half(RR.score_A(ds, m, te, 0), RR.score_A(ds, m, te, 1)); rB = RR.split_half(RR.score_B(ds, m, T, 0)[0], RR.score_B(ds, m, T, 1)[0])
        A, B = cache[f"{key}|A"], cache[f"{key}|B"]; sl = slice(off, off+n) if n else slice(0, T); yy = y[sl]; res = {}
        for wn, (wa, wb) in {"snr": (snr(rA), snr(rB)), "equal": (1., 1.)}.items():
            Zb = rz((wa*rz(blocks(A, w))+wb*rz(blocks(B, w)))/np.hypot(wa, wb)); tick = rz((wa*rz(uniform_filter1d(A, w))+wb*rz(uniform_filter1d(B, w)))/np.hypot(wa, wb))
            s = tick[sl]; g = get_metrics(s, yy, slidingWindow=100); res[f"{wn} oracle"] = dict(std_f1=float(g["Standard-F1"]), vus_pr=float(g["VUS-PR"]))
            rules = {f"BH q={q}": np.repeat(bh(Zb, q), w)[:T][sl] for q in (.01, .05, .10)} | {"decision layer": dl(s)}
            for k, pr in rules.items():
                gp = get_metrics_pred(s, yy, pr.astype(int), slidingWindow=100); e = evaluate(pr, yy.astype(bool))
                res[f"{wn} {k}"] = dict(std_f1=float(gp["Standard-F1"]), aff_f=float(gp["Affiliation-F"]), tick_f1=float(e["tick_f1"]), int_f1=float(e["int_f1"]), ev_r=float(e["ev_r"]), alarm=float(pr.mean()))
            res[f"{wn} max block z"] = dict(value=float(Zb.max()), blocks=len(Zb))
        rows.append(dict(ds=ds, m=m, true_share=float(yy.mean()), w=w, res=res))
        print(ds, m, "w", w, "true %.3f" % yy.mean(), "maxz %.1f" % res["snr max block z"]["value"], {k: (round(v.get("std_f1", 0), 3), round(v.get("int_f1", v.get("vus_pr", 0)), 3), round(v.get("alarm", 0), 3)) for k, v in res.items() if k.startswith("snr") and "max" not in k}, flush=True)
    out = {}
    for ds in ("SMD", "ASD"):
        R = [x["res"] for x in rows if x["ds"] == ds]
        if R: out[ds] = {k: {f: round(float(np.nanmean([x[k][f] for x in R])), 4) for f in R[0][k]} for k in R[0]}
    out["per_machine"] = rows; print(json.dumps({k: v for k, v in out.items() if k != "per_machine"}, indent=1))
    json.dump(out, open(OUT/f"pvalue_bh_v2{'_tune' if TUNE else ''}.json", "w"), indent=1, default=float)
