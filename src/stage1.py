"""Stage 1: detect intervals and save per-channel scores for evaluation."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d as mm
from sklearn.covariance import LedoitWolf

from vision import (
    GRID,
    WIN,
    calib,
    dino_scores,
    drop_flat,
    load_dino,
    patches,
    period,
    ts_to_image,
)
from vision import P as PW

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TSAD_DATA", ROOT / "data"))
OUT = Path(os.environ.get("TSAD_OUTPUT", ROOT / "outputs"))
C0 = OUT / "features"
FE = {ds: C0 / ds for ds in ("SMD", "ASD")}
ALPHA_Z, ALPHA_STRICT, MERGE_GAP = 1.2816, 2.3263, 50


def zs(v):
    return (v - v.mean()) / max(v.std(), 1e-9)


def zs_range(te):
    """Two-row stand-in for the train split: the test p0.5 / p99.5 per channel (dino_scores and drop_flat only read its min / max / ptp)."""
    return np.vstack([np.quantile(te, 0.005, 0), np.quantile(te, 0.995, 0)])


def dino_zs(ds, m, dino=None):
    c = C0 / f"{ds}_{m}_dino_zs.npz"
    if c.exists():
        return np.load(c)["D"]
    te = np.loadtxt(DATA / ds / "test" / f"{m}.txt", delimiter=",", ndmin=2)
    tr = zs_range(te)
    sp, ht = dino_scores(dino or load_dino(), tr, te)
    X = calib(drop_flat(sp, te, tr)) + calib(drop_flat(ht, te, tr))
    d = np.where(np.isfinite(X), X, -np.inf).max(0)
    fin = np.isfinite(d)
    D = np.where(fin, d, d[fin].min() if fin.any() else 0.0)
    np.savez(c, D=D, spike=sp, height=ht)
    return D


def extract(ds, m, dino):
    f = FE[ds] / f"{m}.npz"
    if f.exists():
        return
    t0 = time.time()
    te = np.loadtxt(DATA / ds / "test" / f"{m}.txt", delimiter=",", ndmin=2)
    T, C = te.shape
    W = T // WIN
    g0, g1 = np.quantile(te, 0.005, 0), np.quantile(te, 0.995, 0)
    F = np.zeros((C, W, GRID, 768), np.float16)
    ok = np.zeros((C, W), bool)
    for c in range(C):
        rg = max(g1[c] - g0[c], 1e-6)
        if np.ptp(te[:, c]) < 1e-6:
            continue
        ws = [
            w for w in range(W) if np.ptp(te[w * WIN : (w + 1) * WIN, c]) >= 0.01 * rg
        ]
        for i in range(0, len(ws), 64):
            b = ws[i : i + 64]
            imgs = [
                ts_to_image(
                    te[w * WIN : (w + 1) * WIN, c],
                    min(g0[c], te[w * WIN : (w + 1) * WIN, c].min()),
                    max(g1[c], te[w * WIN : (w + 1) * WIN, c].max()),
                )
                for w in b
            ]
            V = patches(dino, imgs).reshape(len(b), GRID, GRID, -1).mean(1)
            V /= np.linalg.norm(V, axis=-1, keepdims=True) + 1e-9
            F[c, b] = V.astype(np.float16)
            ok[c, b] = True
    np.savez(f, F=F, ok=ok, T=T)
    print(m, "extracted", f"{time.time() - t0:.0f}s", flush=True)


def maha(U, clip):
    live = U.std(0) > 1e-9
    Uc = np.clip(U[:, live], -clip, clip)
    lw = LedoitWolf().fit(Uc)
    d = Uc - lw.location_
    return np.einsum("ti,ij,tj->t", d, lw.precision_, d)


def score_A(ds, m, te, half=None, f=np.log1p, full=False):
    """UZ; half = 0 / 1 builds the usual value from even / odd cycles (or 224-tick blocks without a period) only."""
    T = len(te)
    q = np.load(C0 / f"{ds}_{m}_dino_zs.npz")
    tr = np.vstack([np.quantile(te, 0.005, 0), np.quantile(te, 0.995, 0)])
    X = (
        calib(drop_flat(q["spike"][:, :T], te, tr))
        + calib(drop_flat(q["height"][:, :T], te, tr))
    ).T
    med = np.nanmedian(X, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    U = np.zeros_like(X)
    t = np.arange(T)
    for c in range(X.shape[1]):
        x = X[:, c]
        if x.std() < 1e-9:
            continue
        Pc = period(te[:, c]) if te[:, c].std() > 1e-9 else None
        if Pc:
            u = np.array(
                [
                    np.median(
                        x[k::Pc][half::2]
                        if half is not None and len(x[k::Pc]) > 1
                        else x[k::Pc]
                    )
                    for k in range(Pc)
                ]
            )[t % Pc]
        else:
            u = np.full(
                T, np.median(x[(t // WIN) % 2 == half] if half is not None else x)
            )
        e = x - u
        sc = 1.4826 * np.median(np.abs(e - np.median(e)))
        U[:, c] = e / (sc if sc > 1e-9 else max(e.std(), 1e-6))
    U3 = -np.sort(-np.maximum(U, 0), 1)[:, 2]
    g = np.log1p if f is np.log1p else (lambda v: v)
    a = (zs(f(maha(U, 5))) + zs(g(np.minimum(U3, 20)))) / np.sqrt(2)
    return (a, U) if full else a


def mutual_ref(Fc, okc, ref, frac=0.5):
    """MuSc distance of every window's columns to the closest columns of the REFERENCE windows (self excluded); (W, 16), NaN where no feature."""
    W = len(okc)
    s = np.full((W, GRID), np.nan)
    q = np.where(okc)[0]
    r = np.where(okc & ref)[0]
    if len(r) < 4:
        return s
    Xq = Fc[q].astype(np.float32)
    Xr = Fc[r].astype(np.float32)
    S = (
        (Xq.reshape(-1, Xq.shape[-1]) @ Xr.reshape(-1, Xr.shape[-1]).T)
        .reshape(len(q), GRID, len(r), GRID)
        .max(3)
    )
    S = np.where((q[:, None] == r[None, :])[:, None, :], -np.inf, S)
    D = 1 - np.sort(S, 2)[:, :, ::-1]
    k = max(1, int(round(frac * (len(r) - 1))))
    s[q] = D[:, :, :k].mean(2)
    return s


def score_B(ds, m, T, half=None, f=np.log1p, full=False):
    z = np.load(FE[ds] / f"{m}.npz")
    F, ok = z["F"], z["ok"]
    C, W = ok.shape
    ref = np.ones(W, bool) if half is None else (np.arange(W) % 2 == half)
    X = np.zeros((T, C))
    for c in range(C):
        s = mutual_ref(F[c], ok[c], ref).ravel()
        v = s[np.isfinite(s)]
        if len(v) < 10:
            continue
        md = np.median(v)
        mad = max(1.4826 * np.median(np.abs(v - md)), 1e-6)
        s = np.where(np.isfinite(s), (s - md) / mad, 0.0)
        X[: W * WIN, c] = np.repeat(s, PW)[:T]
    B3 = -np.sort(-X, 1)[:, 2]
    b = (zs(f(maha(X, 20))) + zs(B3)) / np.sqrt(2)
    return (b, W, X) if full else (b, W)


def segments(mask):
    d = np.diff(np.r_[0, np.asarray(mask).astype(int), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def decide_incidents(Z, lo=ALPHA_Z, hi=ALPHA_STRICT, gap=MERGE_GAP):
    """Decision layer (no labels, no VLM): double threshold on the score. Extent = runs of Z above mu + lo*sigma (runs closer than `gap` ticks merged);
    an episode is an incident only if its peak exceeds mu + hi*sigma. The number of incidents therefore differs per machine.
    Evidence: analysis/results/decision_layer_20261123 (SMD, chosen on machine-1, held-out machine-2/3: interval F1 0.321 -> 0.688, tick F1 0.298 -> 0.404, 20/20 machines better)."""
    mu, sd = Z.mean(), Z.std()
    out = []
    for a, b in segments(Z > mu + lo * sd):
        if out and a - out[-1][1] < gap:
            out[-1] = [out[-1][0], int(b)]
        else:
            out.append([int(a), int(b)])
    eps = [dict(start=a, end=b, peak=float(Z[a:b].max())) for a, b in out]
    inc = [e for e in eps if e["peak"] > mu + hi * sd]
    return inc or sorted(eps, key=lambda e: -e["peak"])[:1]


def dl(s):
    k = np.zeros(len(s), bool)
    for e in decide_incidents(s):
        k[e["start"] : e["end"]] = True
    return k


def rz(v):
    v = np.asarray(v, float)
    return (v - np.median(v)) / max(
        (np.quantile(v, 0.75) - np.quantile(v, 0.25)) / 1.349, 1e-12
    )


def detect(ds, m):
    f = (OUT / "stage1" / ds) / f"{m}.npz"
    if f.exists():
        return dict(np.load(f))
    te = np.loadtxt(DATA / ds / "test" / f"{m}.txt", delimiter=",", ndmin=2)
    T = len(te)
    A, U = score_A(ds, m, te, f=np.cbrt, full=True)
    B, _, X = score_B(ds, m, T, f=np.cbrt, full=True)
    L = [e["end"] - e["start"] for e in decide_incidents(score_A(ds, m, te))]
    w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
    S = rz(mm(A, w)) + rz(mm(B, w))
    Z = np.zeros_like(U)
    for c in range(U.shape[1]):
        v = mm(U[:, c], w) + mm(X[:, c], w)
        if v.std() > 1e-9:
            Z[:, c] = rz(v)
    r = dict(S=S, Z=Z.astype(np.float32), mask=dl(S), w=w)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **r)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["SMD", "ASD"])
    parser.add_argument(
        "machines", nargs="*", help="File stems, default: all test files"
    )
    args = parser.parse_args()
    ds = args.dataset
    machines = args.machines or sorted(
        p.stem for p in (DATA / ds / "test").glob("*.txt")
    )
    if not machines:
        parser.error(f"No test files under {DATA / ds / 'test'}")
    FE[ds].mkdir(parents=True, exist_ok=True)
    dino = None
    for m in machines:
        if not (OUT / "stage1" / ds / f"{m}.npz").exists():
            if dino is None:
                dino = load_dino()
            dino_zs(ds, m, dino)
            extract(ds, m, dino)
        r = detect(ds, m)
        print(ds, m, segments(r["mask"]), flush=True)


if __name__ == "__main__":
    main()
