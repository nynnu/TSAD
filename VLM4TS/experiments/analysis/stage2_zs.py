"""Zero-shot Stage2 on the cube-root + z Stage1, built on ONE reference: the channel's nearest other moments in the same test series (11-30).
Principle (the same as Stage1, "the test series is its own reference"): a stretch of a channel is anomalous if it differs from the most similar other stretches
of that channel in the same test. Stage1 measures this difference in DINOv2 space (MuSc); Stage2 SHOWS the same comparison to the VLM and asks what Stage1's
invariances cannot give: whether the difference is abnormal (or a pattern that recurs) and over which indices it lasts.
  Stage1      S = rz(mm(A_cbrt, w)) + rz(mm(B_cbrt, w)); intervals = decision layer (paper_stage2.decide_incidents)
  channels    Z_c = rz(mm(U_c, w) + mm(X_c, w)) (per-channel A and B evidence); candidates = peak Z_c in the interval >= 2.33 (the decision layer's incident z);
              16 at most (two image pages, a budget cap), 3 at least (the 3rd-channel term of Stage1)
  reference   per candidate channel, the K = 5 non-overlapping stretches of the same length elsewhere in the test with the smallest RAW Euclidean distance to
              the displayed window (matrix-profile nearest neighbours, NOT z-normalised: z-normalisation would make the reference level-blind, the invariance
              that hides sustained states in Stage1). The window itself +- its length is excluded (trivial matches), and so is every stretch touching a
              Stage1 interval (12-04): the reference is what Stage1 itself calls normal.
  evidence    image: the channel's window (blue) over its 5 neighbours (grey), Stage1 interval shaded, x axis = window index (index-aware);
              text: per channel the 25 indices that deviate most from the neighbours' median, in units of the neighbours' own spread (index-aware, top-25)
  question    per channel: is_anomaly + up to 2 anomalous index ranges + one-line reason. No scores, no ranking, one call per interval, temperature 0.
Known limit: a recurring fault that Stage1 missed elsewhere can still serve as reference. Labels only in 'eval'.
  python stage2_zs.py prepare                     Stage1, candidates, neighbours, images, prompts, cost (no API)
  python stage2_zs.py run --execute [--pilot 20] [--model gpt-6.2-sol] [--effort medium]   VLM call (paid); --pilot = a seeded random sample of intervals
  python stage2_zs.py eval [--pilot 20] [--model ...] [--effort ...]                       channel metrics on TP ticks + detection (tick F1 / interval F1) + per-interval table"""
import torch  # noqa: F401  (torch DLLs before scipy on Windows)
import sys, json, math, base64
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d as mm
from scipy.signal import fftconvolve
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
CMD = ARGS[0] if ARGS else "prepare"; EXECUTE = "--execute" in ARGS; PILOT = int(ARGS[ARGS.index("--pilot")+1]) if "--pilot" in ARGS else None
import reference_reliability as RR
from pvalue_bh_v2 import rz
from pvalue_bh_threshold import dl
from segment_pooling import runs
from paper_stage2 import decide_incidents
# English prompt (12-04). The Korean GPT-4o run stays in results/stage2_ref_20261130 (its prompts are in its windows.json).
MODEL = ARGS[ARGS.index("--model")+1] if "--model" in ARGS else "gpt-6.2-sol"; EFFORT = ARGS[ARGS.index("--effort")+1] if "--effort" in ARGS else "medium"
PRICE = {"gpt-4o": (2.5e-6, 1e-5), "gpt-6.2-sol": (2e-6, 1e-5), "gpt-6.2-astra": (8e-6, 4e-5), "gpt-6.1-terra": (1e-6, 5e-6)}  # USD per token (in, out)
# 12-04 (2): references skip Stage1's own intervals; the nearest-reference English run stays in results/stage2_en_20261204.
DATA = RR.MV/"SMD"; OUT = HERE/"results/stage2_en_clean_20261204";ST1 = HERE/"results/stage2_zs_20261130/stage1"; IMG = OUT/"images"
RUNS = OUT/"runs"/(MODEL if MODEL.startswith("gpt-4") else f"{MODEL}_{EFFORT}")
MACHINES = sorted(f.stem for f in (DATA/"interpretation_label").glob("*.txt"))
Z_IN, MAX_CH, MIN_CH, PER_PAGE, MAX_PTS, TOP_DEV, K = 2.33, 16, 3, 8, 300, 25, 5
H = RR.PW//2  # time-shift tolerance: half of Stage1's 14-tick column, below the resolution Stage1 can localise
FLOOR = .01   # spread floor = 1 % of the [0, 1] normalised value range (SMD channels are min-max scaled)


def stage1(m):
    f = ST1/f"{m}.npz"
    if f.exists(): return dict(np.load(f))
    te = np.loadtxt(DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2); T = len(te)
    A, U = RR.score_A("SMD", m, te, f=np.cbrt, full=True); B, _, X = RR.score_B("SMD", m, T, f=np.cbrt, full=True)
    L = [e["end"]-e["start"] for e in decide_incidents(RR.score_A("SMD", m, te))]; w = int(np.clip(np.median(L) if L else 51, 15, 201)) | 1
    S = rz(mm(A, w))+rz(mm(B, w)); Z = np.zeros_like(U)
    for c in range(U.shape[1]):
        v = mm(U[:, c], w)+mm(X[:, c], w)
        if v.std() > 1e-9: Z[:, c] = rz(v)
    r = dict(S=S, Z=Z.astype(np.float32), mask=dl(S), w=w); ST1.mkdir(parents=True, exist_ok=True); np.savez(f, **r); return r


def neighbours(x, lo, hi, k=K, flagged=None):
    """Starts of the k nearest non-overlapping stretches of x (raw Euclidean, length hi-lo), excluding [lo-n, hi) (the window and its trivial matches)
    and, when `flagged` (Stage1's own intervals) is given, every stretch that touches one: the reference must be what Stage1 calls normal, otherwise a
    fault that recurs finds its twin as reference (12-04: deviation-rule channel F1 0.494 -> 0.564 on 2,850 candidates, stage2_reference_check.py).
    Falls back to the unfiltered search when fewer than 2 clean stretches exist."""
    n = hi-lo; q = x[lo:hi]; c2 = np.r_[0, np.cumsum(x*x)]; ss = c2[n:]-c2[:-n]
    d = ss+np.dot(q, q)-2*fftconvolve(x, q[::-1], "valid"); d[max(0, lo-n+1):hi] = np.inf
    if flagged is not None:
        cf = np.r_[0, np.cumsum(flagged[:len(x)])]; d = np.where((cf[n:]-cf[:-n]) > 0, np.inf, d)
    out = []
    for s in np.argsort(d, kind="stable"):
        if not np.isfinite(d[s]): break
        if all(abs(s-u) >= n for u in out): out.append(int(s))
        if len(out) == k: break
    return out if len(out) >= 2 or flagged is None else neighbours(x, lo, hi, k)


def shift_dist(v, R):
    """(K, n): |v_t - r_j(t+s)| minimised over |s| <= H, per reference r_j (a recurring pattern a few ticks early or late is the same pattern)."""
    n = len(v); out = np.full((len(R), n), np.inf)
    for s in range(-H, H+1):
        a, b = max(0, -s), min(n, n-s); out[:, a:b] = np.minimum(out[:, a:b], np.abs(v[None, a:b]-R[:, a+s:b+s]))
    return out


def deviation(q, R):
    """Signed, self-calibrated deviation of q from its references: median over references of the shift-tolerant distance, in units of the typical
    distance between the references themselves (leave-one-out). 1 = as far as the channel's usual moments are from each other. Also returns the
    references' own largest deviation (what 'usual' can reach)."""
    med = np.median(R, 0); D = np.median(shift_dist(q, R), 0)
    Dr = np.stack([np.median(shift_dist(R[j], np.delete(R, j, 0)), 0) for j in range(len(R))]); sc = max(float(np.median(Dr)), FLOOR)
    return np.sign(q-med)*D/sc, float(Dr.max()/sc)


def window(T, a, b):
    L = b-a; pad = max(100, L//2); lo, hi = max(0, a-pad), min(T, b+pad); step = max(1, math.ceil((hi-lo)/MAX_PTS)); n = math.ceil((hi-lo)/step)
    return lo, hi, step, n, (a-lo)//step, math.ceil((b-lo)/step)


def blocks(v, ref, step):
    """Downsample by blocks of `step` ticks, keeping in each block the tick farthest from the reference median (a spike survives)."""
    return np.array([v[k:k+step][np.argmax(np.abs(v[k:k+step]-ref[k:k+step]))] for k in range(0, len(v), step)])


FONT = ImageFont.load_default(size=13); SMALL = ImageFont.load_default(size=11)


def draw_page(items, ia, ib, n, path):
    """items: (channel, target (n,), neighbours (K, n)). One panel per channel, 2 columns."""
    PW, PH, M = 690, 190, (46, 22, 10, 26); rows = math.ceil(len(items)/2); im = Image.new("RGB", (2*PW, rows*PH), "white"); d = ImageDraw.Draw(im, "RGBA")
    for k, (c, v, nb) in enumerate(items):
        ox, oy = (k % 2)*PW, (k//2)*PH; x0, y0, x1, y1 = ox+M[0], oy+M[1], ox+PW-M[2], oy+PH-M[3]
        lo_, hi_ = float(min(v.min(), nb.min())), float(max(v.max(), nb.max())); hi_ = hi_ if hi_-lo_ > 1e-9 else lo_+1e-3
        X = lambda i: x0+(x1-x0)*i/max(n-1, 1); Y = lambda u: y1-(y1-y0)*(u-lo_)/(hi_-lo_)
        d.rectangle([X(ia), y0, X(max(ia, ib-1)), y1], fill=(255, 165, 0, 60)); d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
        for r in nb: d.line([(X(i), Y(u)) for i, u in enumerate(r)], fill=(150, 150, 150, 170), width=1)
        d.line([(X(i), Y(u)) for i, u in enumerate(v)], fill=(31, 119, 180), width=2)
        for i in range(0, n, 20):
            d.line([(X(i), y1), (X(i), y1+3)], fill=(80, 80, 80)); d.text((X(i), y1+4), str(i), fill="black", font=SMALL, anchor="mt")
        d.text((ox+4, y0), f"{hi_:.3f}", fill="black", font=SMALL); d.text((ox+4, y1-12), f"{lo_:.3f}", fill="black", font=SMALL); d.text((x0, oy+3), c if isinstance(c, str) else f"ch{c}", fill="black", font=FONT)
    im.save(path)


def prompt(ids, dev_txt, n, step, ia, ib, npages):
    return f"""You are assisting an operator who must decide which channels of a server behaved abnormally.
Anomaly analysis of one server's multivariate time series. Judge each candidate channel from the figures and the deviation table below. Do not guess what a channel measures or why it changed.

## Figures
{npages} figure(s), one panel per candidate channel ({len(ids)} channels; panel title = channel id). Panel order carries no information.
- x axis: window index 0–{n-1} (1 index = {step} tick(s)). y axis: raw value, min–max scaled to [0, 1]; the numbers at the top-left and bottom-left are the panel's max and min.
- Blue: the channel in the current window.
- Grey ({K} lines): the {K} stretches of the same channel, elsewhere in the same test series, closest to the blue window in shape and level, aligned by index. They show how this channel usually looks. No training data is used.
- Orange band (indices {ia}–{ib-1}): the interval flagged by an automatic detector. It often marks only the onset or a spike, so an event may extend beyond it; it may also be a false alarm.

## Deviation table: (index, deviation)
Deviation = distance of blue from the grey lines at that index (offsets of up to ±{H} ticks count as the same shape), divided by the typical distance between the grey lines themselves. 1 means blue differs from the grey lines as much as they differ from each other. Sign: + above, − below the grey lines.
The value in parentheses after each channel is the largest deviation found when each grey line is compared with the others in the same way; blue values below it are within the channel's usual variation.
For each channel, the {TOP_DEV} largest deviations, in index order:
{dev_txt}

## Task
For each channel, compare blue with the grey lines: where they differ, and how. If the grey lines show the same shape (the same spike, level or oscillation), it is a recurring pattern of this channel, not an anomaly. If only blue shows it, it is an anomaly.
- is_anomaly: true or false.
- ranges: if anomalous, up to 2 index ranges from where blue leaves its usual behaviour to where it returns (start ≤ end, within 0–{n-1}). If the departure continues past the orange band, extend the range to its end. Empty list if normal.
- reason: one sentence in English that names the shape (e.g. spike, level shift, drop, oscillation).
Candidate channels: {ids}"""


def schema(ids):
    rg = {"type": "object", "additionalProperties": False, "required": ["start", "end"], "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}}}
    jd = {"type": "object", "additionalProperties": False, "required": ["is_anomaly", "ranges", "reason"], "properties": {"is_anomaly": {"type": "boolean"}, "ranges": {"type": "array", "items": rg}, "reason": {"type": "string"}}}
    return {"type": "json_schema", "json_schema": {"name": "judge", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": ["channel_judgments"], "properties": {
        "channel_judgments": {"type": "object", "additionalProperties": False, "required": [str(c) for c in ids], "properties": {str(c): jd for c in ids}}}}}}


def img_tokens(path):
    w, h = Image.open(path).size; s = min(1., 2048/max(w, h)); w, h = w*s, h*s; s = min(1., 768/min(w, h)); w, h = w*s, h*s
    return 85+170*math.ceil(w/512)*math.ceil(h/512)


def prepare():
    IMG.mkdir(parents=True, exist_ok=True); wins, tok_txt, tok_img = [], 0, 0
    for m in MACHINES:
        r = stage1(m); te = np.loadtxt(DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2); T = len(te); Z = r["Z"][:T]
        for i, (a, b) in enumerate(runs(r["mask"][:T]), 1):
            a, b = int(a), int(b); pk = Z[a:b].max(0); order = [int(c) for c in np.argsort(-pk, kind="stable") if te[:, c].std() > 1e-12]
            cand = sorted(([c for c in order if pk[c] >= Z_IN][:MAX_CH]) or order[:MIN_CH]); cand = cand if len(cand) >= MIN_CH else sorted(order[:MIN_CH])
            lo, hi, step, n, ia, ib = window(T, a, b); items, dev, nbs = [], [], {}
            for c in cand:
                x = te[:T, c]; st = neighbours(x, lo, hi, flagged=r["mask"][:T].astype(bool)); R = np.stack([x[s:s+hi-lo] for s in st]); med = np.median(R, 0)
                dz, rmax = deviation(x[lo:hi], R); dzs = blocks(dz, np.zeros_like(dz), step); top = np.sort(np.argsort(-np.abs(dzs))[:TOP_DEV])
                dev.append(f"ch{c} (grey-to-grey max {rmax:.1f}): "+(", ".join(f"({k}, {dzs[k]:.1f})" for k in top) if np.abs(dzs).max() >= .05 else "0.0 at every index (identical to the grey lines)"))
                items.append((c, blocks(x[lo:hi], med, step), np.stack([blocks(rr, med, step) for rr in R]))); nbs[c] = st
            pages = [items[k:k+PER_PAGE] for k in range(0, len(items), PER_PAGE)]; paths = []
            for p, it in enumerate(pages, 1):
                path = IMG/f"{m}_iv{i}_p{p}.png"; draw_page(it, ia, ib, n, path); paths.append(path.name); tok_img += img_tokens(path)
            text = prompt(cand, "\n".join(dev), n, step, ia, ib, len(pages)); tok_txt += len(text)//1.6
            wins.append(dict(entity=m, interval=i, start=a, end=b, lo=lo, step=step, n=n, candidates=cand, neighbours=nbs, images=paths, prompt=text))
        print(m, "intervals", sum(w["entity"] == m for w in wins), flush=True)
    json.dump(wins, open(OUT/"windows.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    out_tok = sum(40+50*len(w["candidates"]) for w in wins); usd = (tok_txt+tok_img)*2.5e-6+out_tok*1e-5
    print(f"{len(wins)} intervals, {sum(len(w['images']) for w in wins)} images; tokens ~ text {tok_txt:.0f} + image {tok_img:.0f} in, ~{out_tok} out -> GPT-4o ~ ${usd:.1f} for all")


def selected():
    W = json.load(open(OUT/"windows.json", encoding="utf-8"))
    if PILOT: W = [W[i] for i in sorted(np.random.default_rng(0).choice(len(W), PILOT, replace=False))]
    return W


def run():
    from dotenv import load_dotenv; from openai import OpenAI
    load_dotenv(HERE.parents[1]/".env", override=True); client = OpenAI(max_retries=4, timeout=300); RUNS.mkdir(parents=True, exist_ok=True); cost = 0.
    for w in selected():
        tgt = RUNS/f"{w['entity']}_iv{w['interval']}.json"
        if tgt.exists(): continue
        content = [{"type": "text", "text": w["prompt"]}]+[{"type": "image_url", "image_url": {"url": "data:image/png;base64,"+base64.b64encode((IMG/p).read_bytes()).decode(), "detail": "high"}} for p in w["images"]]
        kw = dict(temperature=0, max_tokens=4000) if MODEL.startswith("gpt-4") else dict(reasoning_effort=EFFORT, max_completion_tokens=32000)  # reasoning models: no temperature
        r = client.chat.completions.create(model=MODEL, response_format=schema(w["candidates"]), messages=[{"role": "user", "content": content}], **kw)
        d = json.loads(r.choices[0].message.content); u = r.usage; pin, pout = PRICE[MODEL]; cost += u.prompt_tokens*pin+u.completion_tokens*pout
        json.dump(dict(model=r.model, effort=None if MODEL.startswith("gpt-4") else EFFORT, window={k: v for k, v in w.items() if k != "prompt"}, response=d, usage=u.model_dump()),
                  open(tgt, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(w["entity"], w["interval"], "anomalous", sum(v["is_anomaly"] for v in d["channel_judgments"].values()), "/", len(w["candidates"]), f"${cost:.2f}", flush=True)


# --- channel metrics, as sota_comparison/eval/eval_channel.py on the stage2-v4 branch (not in this checkout) ---
PS = (100, 150)
def gt_channel_map(e, T):
    g = [None]*T
    for line in open(DATA/"interpretation_label"/f"{e}.txt"):
        rg, cs = line.strip().split(":"); a, b = map(int, rg.split("-")); chs = {int(c)-1 for c in cs.split(",")}
        for t in range(a, min(b, T-1)+1): g[t] = chs
    return g
def hit(order, gt, p): k = min(int(p/100*len(gt)), len(order)); return len(set(order[:k]) & gt)/len(gt)
def ndcg5(order, gt): return sum(1/np.log2(i+2) for i, c in enumerate(order[:5]) if c in gt)/sum(1/np.log2(i+2) for i in range(min(5, len(gt))))
def score_ticks(S, ticks, gts, boost):
    S = np.where(np.isfinite(S), S, -1e9)+1e9*boost; row = {f"HitRate@{p}%": [] for p in PS}; row["NDCG@5"] = []
    for t in ticks:
        order = list(np.argsort(-S[:, t], kind="stable"))
        for p in PS: row[f"HitRate@{p}%"].append(hit(order, gts[t], p))
        row["NDCG@5"].append(ndcg5(order, gts[t]))
    return row


def evaluate_all():
    import pandas as pd
    from threshold_experiment import evaluate
    sel = {(w["entity"], w["interval"]) for w in selected()}; WIN = {(w["entity"], w["interval"]): w for w in json.load(open(OUT/"windows.json", encoding="utf-8"))}
    ch = {n: {} for n in ("Stage1", "Stage1→VLM", "완벽한 Stage2")}; det, per, units = [], [], []
    for m in MACHINES:
        r = stage1(m); y = np.loadtxt(DATA/"test_label"/f"{m}.txt", delimiter=",").astype(int) > 0; T = min(len(y), len(r["mask"])); y = y[:T]
        Z = r["Z"][:T].T.astype(float); mask = r["mask"][:T]; gts = gt_channel_map(m, T); keep, ext = mask.copy(), mask.copy()
        for i, (a, b) in enumerate(runs(mask), 1):
            f = RUNS/f"{m}_iv{i}.json"
            if (m, i) not in sel or not f.exists(): continue
            w = WIN[(m, i)]; J = json.load(open(f, encoding="utf-8"))["response"]["channel_judgments"]; pick = [int(c) for c, v in J.items() if v["is_anomaly"]]
            ticks = [t for t in range(a, b) if y[t] and gts[t]]; vlm = np.zeros_like(Z, bool); vlm[pick, a:b] = True; perf = np.zeros_like(Z, bool)
            for t in ticks: perf[list(set(w["candidates"]) & gts[t]), t] = True
            sc = {}
            for name, bo in (("Stage1", np.zeros_like(Z, bool)), ("Stage1→VLM", vlm), ("완벽한 Stage2", perf)):
                sc[name] = score_ticks(Z, ticks, gts, bo)
                for k, v in sc[name].items(): ch[name].setdefault(k, []).extend(v)
            if ticks: units.append({k: (np.sum(sc["Stage1→VLM"][k])-np.sum(sc["Stage1"][k]), len(ticks)) for k in sc["Stage1"]})
            keep[a:b] = bool(pick); ext[a:b] = False; rs = [g for c in pick for g in J[str(c)]["ranges"]]
            if pick and not rs: ext[a:b] = True
            for g in rs: s0, s1 = sorted((g["start"], g["end"])); ext[max(0, w["lo"]+s0*w["step"]):min(T, w["lo"]+(s1+1)*w["step"])] = True
            gtc = set().union(*[gts[t] for t in ticks]) if ticks else set(); e0 = [(p, q) for p, q in runs(y) if q > a and p < b]
            ev = np.zeros(T, bool)
            for p, q in e0: ev[p:q] = True
            new = np.zeros(T, bool); new[[t for t in range(T) if ext[t] and not mask[t]]] = True
            per.append(dict(machine=m, iv=i, L=b-a, label_in_interval=bool(y[a:b].any()), n_cand=len(w["candidates"]), n_pick=len(pick), gt_ch=len(gtc),
                            gt_ch_picked=len(gtc & set(pick)), gt_ch_in_cand=len(gtc & set(w["candidates"])), event_ticks=int(ev.sum()),
                            covered_before=int((ev & mask).sum()), covered_after=int((ev & ext).sum()), added_ticks=int(new.sum()), added_on_label=int((new & y).sum())))
        for name, k in (("Stage1", mask), ("VLM 유지/제거", keep), ("VLM 유지/제거+범위", ext)): det.append(dict(machine=m, variant=name) | evaluate(k, y))
    cs = pd.DataFrame({n: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for n, d in ch.items()}); cs.loc["TP ticks"] = len(ch["Stage1"].get("NDCG@5", []))
    rng = np.random.default_rng(0); bs = {}
    for k in units[0]:
        d_ = np.array([u[k][0] for u in units]); n_ = np.array([u[k][1] for u in units]); B = [d_[i].sum()/n_[i].sum() for i in rng.integers(0, len(units), (2000, len(units)))]
        bs[k] = f"{d_.sum()/n_.sum():+.3f} [{np.quantile(B, .025):+.3f}, {np.quantile(B, .975):+.3f}]"
    cs["VLM−Stage1 (95% CI, 구간 부트스트랩)"] = pd.Series(bs)
    dd = pd.DataFrame(det).groupby("variant")[["tick_f1", "int_f1", "int_p", "ev_r", "alarm"]].mean().round(3); pp = pd.DataFrame(per)
    tag = f"_pilot{PILOT}" if PILOT else ""; cs.to_csv(OUT/f"eval_channel{tag}.csv"); dd.to_csv(OUT/f"eval_detection{tag}.csv"); pp.to_csv(OUT/f"eval_intervals{tag}.csv", index=False)
    print(f"answered intervals: {len(pp)}"); print(cs.to_string()); print(dd.to_string()); print(pp.to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if CMD == "prepare": prepare()
    elif CMD == "run":
        if not EXECUTE: sys.exit("paid GPT-4o calls: add --execute")
        run()
    elif CMD == "eval": evaluate_all()
