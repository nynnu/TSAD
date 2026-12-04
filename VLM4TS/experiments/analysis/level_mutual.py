"""LEVEL MUTUAL SCORING: the missing invariance class. Declared 12-01 before any number.
Synthesis of the experiments: 97 % of the residual error is (a) the MIDDLE of long events (shape normal, level unusual) and (b) false intervals that
recur at the SAME magnitude elsewhere. The confirmed Stage1 compares SHAPES (per-window scale, DINOv2) and is magnitude-blind by construction; the raw
level probe (11-30) cut 'under', raw recurrence (12-01) found false intervals, and magnitude-invariant variants were worse. One component should do both:
'test is its own reference' applied to the multivariate LEVEL state, magnitude kept.
  state      per channel signed robust z against the channel's whole-test median / MAD (fixed scale, no per-window normalisation)
  blocks     14-tick blocks (one Stage1 column), block descriptor = mean state over the block (live channels)
  mutual     distance to every OTHER block (Euclidean / sqrt(C)); score = mean of the closest 30 % (MuSc interval average, as Stage1):
             a state shared by >= 30 % of the test is ordinary (long aftermath gets absorbed), a rare state stays high
  L(t)       block score at tick t; then exactly like a Stage1 branch: rz(moving mean over w); combined = confirmed (A+B) + L
Predictions (fixed): on SMD 'under' AND 'false' both fall, label-free tick F1 and interval F1 both rise; on ASD no loss (the 11-30 raw-level probe lost there).
Reported with the 11-30 probe (A+B+raw level) for comparison. Same 20 SMD (Eva) + 12 ASD machines, same decision layer.
  python level_mutual.py   -> results/resid_dino_20261125/level_mutual.json"""
import torch  # noqa: F401
import sys, json, numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter1d as mm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
import reference_reliability as RR
from pvalue_bh_v2 import rz
from pvalue_bh_threshold import dl
from segment_pooling import anatomy
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics, get_metrics_pred
from threshold_experiment import evaluate
OUT = HERE/"results/resid_dino_20261125"; LOG = dict(np.load(OUT/"final_scores.npz")); CB = dict(np.load(OUT/"final_scores_cbrt.npz")); COL, FRAC = 14, .3


def level_mutual(te):
    T = len(te); med = np.median(te, 0); mad = 1.4826*np.median(np.abs(te-med), 0); live = mad > 1e-9
    Z = (te[:, live]-med[live])/mad[live]; nb = T//COL; Bk = Z[:nb*COL].reshape(nb, COL, -1).mean(1); C = Bk.shape[1]
    G = Bk@Bk.T; sq = np.diag(G); D = np.sqrt(np.maximum(sq[:, None]+sq[None, :]-2*G, 0)/max(C, 1)); np.fill_diagonal(D, np.inf)
    k = max(1, int(round(FRAC*(nb-1)))); s = np.sort(D, 1)[:, :k].mean(1); L = np.repeat(s, COL)
    return np.r_[L, np.full(T-len(L), s[-1])]


def level_cols(te):
    """Per-channel version (added 12-01 after the injection test showed the pooled version dilutes a 3-of-38-channel shift; the pooled one also broke
    'one operator, two representations': branch B scores each channel by mutual comparison and THEN aggregates channels). Per channel: robust z on the
    whole-test scale, 14-tick block means, distance to every other block, mean of the closest 30 %. Returns (C, W, 16) column scores for
    eval_state_branch.branch (the same channel aggregation as branch B); flat channels = NaN."""
    T, C = te.shape; W = T//224; nb = W*16; out = np.full((C, W, 16), np.nan)
    med = np.median(te, 0); mad = 1.4826*np.median(np.abs(te-med), 0); k = max(1, int(round(FRAC*(nb-1))))
    for c in range(C):
        if mad[c] <= 1e-9 or nb < 10: continue
        b = ((te[:nb*COL, c]-med[c])/mad[c]).reshape(nb, COL).mean(1); D = np.abs(b[:, None]-b[None, :]); np.fill_diagonal(D, np.inf)
        out[c] = np.partition(D, k-1, 1)[:, :k].mean(1).reshape(W, 16)
    return out


if __name__ == "__main__":
    rows = []
    for ds, m, off, n in RR.items():
        k = f"{ds}|{m}"; A, B = CB[f"{k}|A"], CB[f"{k}|B"]; T = len(A); y = np.loadtxt(RR.MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int)[:T]
        te = np.loadtxt(RR.MV/ds/"test"/f"{m}.txt", delimiter=",", ndmin=2)[:T]; Ls = [e["end"]-e["start"] for e in decide_incidents(LOG[f"{k}|A"])]; w = int(np.clip(np.median(Ls) if Ls else 51, 15, 201)) | 1
        med = np.median(te, 0); mad = 1.4826*np.median(np.abs(te-med), 0); live = mad > 1e-9; Zab = np.abs((te[:, live]-med[live])/mad[live])
        lev = rz(mm(np.cbrt(-np.sort(-Zab, 1)[:, 2]), w)); base = rz(mm(A, w))+rz(mm(B, w)); L = rz(mm(level_mutual(te), w))
        V = {"confirmed (A+B)": base, "A+B+raw level (11-30 probe)": base+lev, "A+B+level mutual": base+L, "level mutual only": L}
        sl = slice(off, off+n) if n else slice(0, T); yy = y[sl]; res = {}
        for name, s in V.items():
            s = s[sl]; g = get_metrics(s, yy, slidingWindow=100); pr = dl(s); e = evaluate(pr, yy.astype(bool))
            res[name] = dict(std_f1=float(g["Standard-F1"]), vus_pr=float(g["VUS-PR"]), lf_tick_f1=float(e["tick_f1"]), lf_int_f1=float(e["int_f1"]), lf_ev_r=float(e["ev_r"]),
                             lf_int_p=float(e["int_p"])) | {f"fix_{a}": float(b) for a, b in anatomy(s, yy.astype(bool)).items()}
        rows.append(dict(ds=ds, m=m, res=res)); print(ds, m, {a: (round(b["std_f1"], 3), round(b["lf_tick_f1"], 3)) for a, b in res.items()}, flush=True)
    names = list(rows[0]["res"]); fields = list(rows[0]["res"][names[0]]); out = {}
    for ds in ("SMD", "ASD"):
        R = [x for x in rows if x["ds"] == ds]; out[ds] = {v: {f: round(float(np.mean([x["res"][v][f] for x in R])), 4) for f in fields} for v in names}
        base = "confirmed (A+B)"
        for v in names[1:3]:
            d = np.array([[x["res"][v][f]-x["res"][base][f] for f in ("std_f1", "lf_tick_f1", "lf_int_f1")] for x in R]); idx = np.random.default_rng(0).integers(0, len(R), (2000, len(R)))
            out[ds][f"{v} - confirmed (machine bootstrap)"] = {f: f"{d[:, j].mean():+.4f} [{np.quantile(d[idx, j].mean(1), .025):+.4f}, {np.quantile(d[idx, j].mean(1), .975):+.4f}] wins {int((d[:, j] > 0).sum())}/{len(R)}" for j, f in enumerate(("std_f1", "lf_tick_f1", "lf_int_f1"))}
    out["per_machine"] = rows; print(json.dumps({a: b for a, b in out.items() if a != "per_machine"}, indent=1))
    json.dump(out, open(OUT/"level_mutual.json", "w"), indent=1)
