"""Line plots, DINOv2 patch features and the two fixed probes."""

import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
WIN, GRID = 224, 16
P = WIN // GRID
DINO_BATCH = int(os.environ.get("VLM4TS_DINO_BATCH", "256"))


def ts_to_image(x, g_min, g_max, size=224):
    """세로 눈금 g_min~g_max로 선 그래프 그림 (흰 바탕, 검은 선 두께 2)"""
    normed = np.clip((x - g_min) / (g_max - g_min + 1e-8), 0.0, 1.0)
    xs = (np.arange(len(x)) * (size - 1) / (len(x) - 1)).astype(int)
    ys = np.clip(size - 1 - (normed * (size - 5) + 2).astype(int), 0, size - 1)
    img = Image.new("RGB", (size, size), "white")
    ImageDraw.Draw(img).line(
        list(zip(xs.tolist(), ys.tolist())), fill=(0, 0, 0), width=2
    )
    return img


# ── DINOv2: spike 점수 + 높이 점수 ──────────────────────────────────
def load_dino():
    import torch
    from torchvision import transforms

    dev = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    m = (
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", verbose=False)
        .to(dev)
        .eval()
    )
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return m, tf, dev


def patches(dino, imgs):
    import torch

    m, tf, dev = dino
    with torch.no_grad():
        return (
            m.forward_features(torch.stack([tf(im) for im in imgs]).to(dev))[
                "x_norm_patchtokens"
            ]
            .cpu()
            .numpy()
        )  # (N, 256, 768)


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(
            "numpy._core"
        ):  # written under numpy 2, read under numpy 1
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _load_model(path):
    """Load a pickled sklearn model. The saved models import numpy._core (numpy 2); numpy 1 only has numpy.core."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError as e:
        if "numpy._core" not in str(e):
            raise
        with open(path, "rb") as f:
            return _CompatUnpickler(f).load()


def dino_scores(dino, tr, te, window_stride=1):
    """채널 × 틱 spike 점수, 높이 점수 (열 14틱마다 같은 값). 그림을 못 그리는 채널은 NaN"""
    sc0, clf = _load_model(HERE / "models" / "spike_direction.pkl")
    sc1, reg = _load_model(HERE / "models" / "height_v3.pkl")
    T, C = te.shape
    nwin = T // WIN
    spike = np.full((C, T), np.nan, np.float32)
    height = np.full((C, T), np.nan, np.float32)
    for c in range(C):
        g0, g1 = float(tr[:, c].min()), float(tr[:, c].max())
        if g1 - g0 < 1e-6:  # train 상수 채널
            if np.ptp(te[:, c]) < 1e-6:
                continue  # test도 상수면 건너뜀
            g0, g1 = 0.0, 1.0  # test에서 움직이면 0~1 눈금
        windows = list(range(0, nwin, window_stride))

        def render(w):
            x = te[w * WIN : (w + 1) * WIN, c]
            return ts_to_image(x, min(g0, x.min()), max(g1, x.max()))

        # Rendering PIL line plots, not DINO itself, is the dominant CPU-side
        # cost.  Render each GPU batch concurrently so DINO receives a much
        # larger continuous stream of already prepared images.
        workers = min(8, os.cpu_count() or 1, DINO_BATCH)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for s0 in range(0, len(windows), DINO_BATCH):
                batch_windows = windows[s0 : s0 + DINO_BATCH]
                imgs = list(pool.map(render, batch_windows))
                for w, V in zip(batch_windows, patches(dino, imgs)):
                    sl = slice(w * WIN, (w + 1) * WIN)
                    spike[c, sl] = np.repeat(
                        clf.decision_function(sc0.transform(V))
                        .reshape(GRID, GRID)
                        .max(0),
                        P,
                    )  # 열마다 16행 최댓값
                    v = V.reshape(GRID, GRID, -1)
                    F = np.concatenate(
                        [v.max(0), v.mean(0)], 1
                    )  # 열 특징 [최댓값, 평균]
                    height[c, sl] = np.repeat(reg.predict(sc1.transform(F)), P)
    return spike, height


# ── 보정 ───────────────────────────────────────────────────────────
def drop_flat(raw, te, tr):
    """움직임이 train 범위의 1% 미만인 그림은 점수 없음 (평평한 채널 부풀림 방지)"""
    r = raw.astype(float).copy()
    rg = np.ptp(tr, 0)
    rg = np.where(rg < 1e-6, 1.0, rg)
    for w in range(raw.shape[1] // WIN):
        r[
            np.ptp(te[w * WIN : (w + 1) * WIN], 0) < 0.01 * rg, w * WIN : (w + 1) * WIN
        ] = np.nan
    return r


def calib(raw):
    """채널별 보정: (점수 − 그 채널 test 중앙값) ÷ 그 채널 test MAD"""
    out = np.full_like(raw, np.nan)
    for c in range(raw.shape[0]):
        v = raw[c, ::P]
        v = v[np.isfinite(v)]
        if len(v) < 10:
            continue
        med = np.median(v)
        out[c] = (raw[c] - med) / max(1.4826 * np.median(np.abs(v - med)), 1e-6)
    return out


# ── 탈주기 ─────────────────────────────────────────────────────────
def _season_skill(a, seg, p, offset):
    """1 - SSE(seasonal profile of `a` with period p) / SSE(constant mean of `a`) on `seg`, which starts `offset` ticks after a began."""
    prof = np.array([a[k::p].mean() for k in range(p)])
    return 1 - ((seg - prof[(offset + np.arange(len(seg))) % p]) ** 2).sum() / max(
        ((seg - a.mean()) ** 2).sum(), 1e-12
    )


def period(x, lo=5, hi=1000, draws=100, level=0.99):
    """Dominant period of x that also predicts held-out data, else None.

    Candidate = FFT peak of the first two thirds (>= 3x the band median), refined to the integer period within 4% that
    best fits that same part (the FFT grid is too coarse for long periods: 691 instead of 700 drifts 240 ticks over 27
    cycles). The old rule stopped at the FFT peak, which exists in white noise once the series has more than ~500
    frequency bins (100% of white noise at 28,000 ticks); on SMD train its periods predicted the later half no better
    than random periods (median skill -0.011 vs null -0.009; 35% beat a random-period 95% bar). Here the candidate must
    also beat a constant and the `level` quantile of `draws` random periods in [lo, hi] on the last third, with the
    profile built from the first two thirds. Pure noise passes in 3-10% of series, a real period in 12 of 12 trials."""
    x = np.asarray(x, float)
    cut = 2 * len(x) // 3
    a, b = x[:cut], x[cut:]
    xc = a - a.mean()
    if xc.std() < 1e-9:
        return None
    f = np.abs(np.fft.rfft(xc))
    fr = np.fft.rfftfreq(len(xc))
    m = (fr > 1 / hi) & (fr < 1 / lo)
    if not m.any() or f[m].max() < 3 * np.median(f[m]):
        return None  # no peak at all
    p = int(np.clip(round(1 / fr[m][np.argmax(f[m])]), lo, hi))
    p = max(
        (q for q in range(int(p * 0.96), int(p * 1.04) + 1) if lo <= q <= hi),
        key=lambda q: _season_skill(a, a, q, 0),
    )
    if len(a) < 2 * p or len(b) < p:
        return None  # too short to validate
    rng = np.random.default_rng(0)
    bar = max(
        0.0,
        np.quantile(
            [_season_skill(a, b, int(q), cut) for q in rng.integers(lo, hi + 1, draws)],
            level,
        ),
    )
    return p if _season_skill(a, b, p, cut) > bar else None
