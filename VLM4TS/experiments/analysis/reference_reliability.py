"""Feasibility of 'reference reliability' as the principle behind the hand fusion of the zero-shot DINOv2 Stage1. Declared before the numbers (11-27).
View: both branches score a tick against a REFERENCE taken from the test series itself - branch A (head score UZ) against the channel's usual value at the same
phase, branch B (MuSc50) against the channel's other windows. A reference is reliable if the score barely changes when it is built from half of it.
Reliability r = Spearman-Brown corrected split-half rank correlation (machine-level aggregated score, half = odd vs even cycles for A, odd vs even windows for B).
Question 1 (diagnostic): is B less reliable on ASD (19 windows / channel) than on SMD (~127), and does r_B predict per machine whether adding B helps?
Question 2 (replacement): do reliability weights replace the fixed rank average - keep SMD (0.514 / 0.512) and approach A-only on ASD (0.547 / 0.667)?
Variants, all with the machine's adaptive window (median Stage1 incident length on UZ, [15, 201], odd):
  A          rk(UZ)                        current A-only
  A+B        rk(UZ) + rk(B)                current final
  r-weight   r_A rk(UZ) + r_B rk(B)
  snr-weight w = sqrt(r) / (1 - r)  (loading / uniqueness of a standardised score with reliability r)
Metrics: TSB-AD get_metrics (oracle Standard-F1 / Affiliation-F, VUS-PR, AUC-PR). SMD = TSB-AD-M Eva-20 files, ASD = 12 machines. Usage: python reference_reliability.py"""
import torch  # noqa: F401
import sys, json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from scipy.stats import rankdata, spearmanr
from sklearn.covariance import LedoitWolf
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT/"stage1_final"), str(ROOT/"pipeline_final"), str(ROOT/"analysis")]; sys.argv = sys.argv[:1]
from stage1 import drop_flat, calib, period, WIN, GRID, P as PW
from paper_stage2 import decide_incidents
from TSB_AD.evaluation.metrics import get_metrics
import tsbad_smd_eval as E
C0 = ROOT/"analysis/results/testonly_20261124/cache"; MV = ROOT.parent/"mv_data"
FE = {"SMD": ROOT/"analysis/results/musc_dino_20261125/feats", "ASD": ROOT/"analysis/results/musc_dino_asd/feats"}
zs = lambda v: (v-v.mean())/max(v.std(), 1e-9); rk = lambda v: rankdata(v)/len(v)


def maha(U, clip):
    live = U.std(0) > 1e-9; Uc = np.clip(U[:, live], -clip, clip); lw = LedoitWolf().fit(Uc); d = Uc-lw.location_; return np.einsum("ti,ij,tj->t", d, lw.precision_, d)


def score_A(ds, m, te, half=None, f=np.log1p, full=False):
    """UZ; half = 0 / 1 builds the usual value from even / odd cycles (or 224-tick blocks without a period) only."""
    T = len(te); q = np.load(C0/f"{ds}_{m}_dino_zs.npz"); tr = np.vstack([np.quantile(te, .005, 0), np.quantile(te, .995, 0)])
    X = (calib(drop_flat(q["spike"][:, :T], te, tr))+calib(drop_flat(q["height"][:, :T], te, tr))).T
    med = np.nanmedian(X, 0); med = np.where(np.isfinite(med), med, 0.); X = np.where(np.isfinite(X), X, med); U = np.zeros_like(X); t = np.arange(T)
    for c in range(X.shape[1]):
        x = X[:, c]
        if x.std() < 1e-9: continue
        Pc = period(te[:, c]) if te[:, c].std() > 1e-9 else None
        if Pc:
            u = np.array([np.median(x[k::Pc][half::2] if half is not None and len(x[k::Pc]) > 1 else x[k::Pc]) for k in range(Pc)])[t % Pc]
        else:
            u = np.full(T, np.median(x[(t//WIN) % 2 == half] if half is not None else x))
        e = x-u; sc = 1.4826*np.median(np.abs(e-np.median(e))); U[:, c] = e/(sc if sc > 1e-9 else max(e.std(), 1e-6))
    U3 = -np.sort(-np.maximum(U, 0), 1)[:, 2]; g = np.log1p if f is np.log1p else (lambda v: v)
    a = (zs(f(maha(U, 5)))+zs(g(np.minimum(U3, 20))))/np.sqrt(2); return (a, U) if full else a


def mutual_ref(Fc, okc, ref, frac=.5):
    """MuSc distance of every window's columns to the closest columns of the REFERENCE windows (self excluded); (W, 16), NaN where no feature."""
    W = len(okc); s = np.full((W, GRID), np.nan); q = np.where(okc)[0]; r = np.where(okc & ref)[0]
    if len(r) < 4: return s
    Xq = Fc[q].astype(np.float32); Xr = Fc[r].astype(np.float32)
    S = (Xq.reshape(-1, Xq.shape[-1])@Xr.reshape(-1, Xr.shape[-1]).T).reshape(len(q), GRID, len(r), GRID).max(3)
    S = np.where((q[:, None] == r[None, :])[:, None, :], -np.inf, S)
    D = 1-np.sort(S, 2)[:, :, ::-1]; k = max(1, int(round(frac*(len(r)-1)))); s[q] = D[:, :, :k].mean(2); return s


def score_B(ds, m, T, half=None, f=np.log1p, full=False):
    z = np.load(FE[ds]/f"{m}.npz"); F, ok = z["F"], z["ok"]; C, W = ok.shape; ref = np.ones(W, bool) if half is None else (np.arange(W) % 2 == half); X = np.zeros((T, C))
    for c in range(C):
        s = mutual_ref(F[c], ok[c], ref).ravel(); v = s[np.isfinite(s)]
        if len(v) < 10: continue
        md = np.median(v); mad = max(1.4826*np.median(np.abs(v-md)), 1e-6); s = np.where(np.isfinite(s), (s-md)/mad, 0.); X[:W*WIN, c] = np.repeat(s, PW)[:T]
    B3 = -np.sort(-X, 1)[:, 2]; b = (zs(f(maha(X, 20)))+zs(B3))/np.sqrt(2); return (b, W, X) if full else (b, W)


def split_half(a, b): r = spearmanr(a, b)[0]; r = max(float(r), 0.); return 2*r/(1+r)


def items():
    for i, (m, off) in sorted(E.MAP.items()):
        if i in (6, 16): continue
        n = len(pd.read_csv(glob.glob(str(E.TS/f"*_SMD_id_{i}_*.csv"))[0]).iloc[:, -1]); yield "SMD", m, off, n
    for f in sorted((MV/"ASD/test").glob("*.txt")): yield "ASD", f.stem, 0, None


if __name__ == "__main__":
    rows = []
    for ds, m, off, n in items():
        te = np.loadtxt(MV/ds/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(MV/ds/"test_label"/f"{m}.txt", delimiter=",").ravel().astype(int); T = min(len(te), len(y)); te, y = te[:T], y[:T]
        A = score_A(ds, m, te); B, W = score_B(ds, m, T)
        rA = split_half(score_A(ds, m, te, 0), score_A(ds, m, te, 1)); rB = split_half(score_B(ds, m, T, 0)[0], score_B(ds, m, T, 1)[0])
        L = [e["end"]-e["start"] for e in decide_incidents(A)]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
        snr = lambda r: np.sqrt(r)/(1-min(r, .999))
        V = {"A": rk(A), "A+B": rk(A)+rk(B), "r-weight": rA*rk(A)+rB*rk(B), "snr-weight": snr(rA)*rk(A)+snr(rB)*rk(B)}
        sl = slice(off, off+n) if n else slice(0, T); res = {}
        for k, s in V.items(): res[k] = {x: float(v) for x, v in get_metrics(uniform_filter1d(s, w)[sl], y[sl], slidingWindow=100).items() if x in ("Standard-F1", "VUS-PR", "AUC-PR", "Affiliation-F")}
        rows.append(dict(ds=ds, m=m, W=W, rA=rA, rB=rB, win=w, res=res))
        print(ds, m, "W", W, "rA %.3f rB %.3f" % (rA, rB), {k: (round(v["Standard-F1"], 3), round(v["VUS-PR"], 3)) for k, v in res.items()}, flush=True)
    out = {}
    for ds in ("SMD", "ASD"):
        R = [r for r in rows if r["ds"] == ds]
        out[ds] = dict(mean_rA=round(float(np.mean([r["rA"] for r in R])), 3), mean_rB=round(float(np.mean([r["rB"] for r in R])), 3),
                       variants={k: {x: round(float(np.mean([r["res"][k][x] for r in R])), 4) for x in R[0]["res"][k]} for k in R[0]["res"]})
    g = [r["res"]["A+B"]["VUS-PR"]-r["res"]["A"]["VUS-PR"] for r in rows]; gf = [r["res"]["A+B"]["Standard-F1"]-r["res"]["A"]["Standard-F1"] for r in rows]
    out["rB vs gain of adding B (all 32 machines, Spearman)"] = dict(VUS_PR=round(float(spearmanr([r["rB"] for r in rows], g)[0]), 3), Std_F1=round(float(spearmanr([r["rB"] for r in rows], gf)[0]), 3))
    out["rB-rA vs gain"] = dict(VUS_PR=round(float(spearmanr([r["rB"]-r["rA"] for r in rows], g)[0]), 3))
    out["per_machine"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "res"} | {"gain_vus": round(gi, 3)} for r, gi in zip(rows, g)]
    print(json.dumps({k: v for k, v in out.items() if k != "per_machine"}, indent=1))
    json.dump(out, open(ROOT/"analysis/results/resid_dino_20261125/reference_reliability.json", "w"), indent=1, default=float)
