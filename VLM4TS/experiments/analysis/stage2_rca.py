"""Stage2 as zero-shot root-cause analysis (RCA), redesigned 12-04 from the failure of the neighbour-comparison Stage2 (stage2_zs.py).
Diagnosis: that Stage2 showed the VLM the same evidence Stage1 already uses (the channel vs its nearest stretches of the same test) and asked for a binary
verdict per channel; the verdicts were exactly as precise as Stage1's own top-k (0.394 vs 0.391) and, overwriting Stage1's order, lowered HitRate.
Principles of this design:
  1 different information  the operator's view: each candidate's raw signal over a LONG stretch around the event, so the model judges whether the change
                           stands out from the channel's own history (its own noise level, whether the pattern recurs) - what a distance score cannot.
  2 context is the reference  no hand-picked neighbour stretches; the channel's own history in the same test series is the reference.
  3 listwise              all candidates on one shared x axis, scored relative to one another (comparison is more stable than absolute verdicts).
  4 the metric's currency  a 0-100 score per channel; the final order FUSES Stage1's rank and the VLM's rank (rank sum, no parameter) instead of overwriting.
  5 RCA only              no time ranges: 'when' is Stage1's job (VLM ranges lowered interval F1 in every run).
Labels only in 'eval'. Candidates are the same as stage2_zs (read from its windows.json).
  python stage2_rca.py prepare [--all-channels]                                  images + prompts (no API)
  python stage2_rca.py run --execute [--pilot 20] [--model gpt-6.1-terra] [--effort none]
  python stage2_rca.py eval [--pilot 20] [--model ...] [--effort ...]"""
import torch  # noqa: F401
import sys, json, math, base64
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]+["eval"]
import stage2_zs as Z
CMD = ARGS[0] if ARGS else "prepare"; PILOT = int(ARGS[ARGS.index("--pilot")+1]) if "--pilot" in ARGS else None
MODEL = ARGS[ARGS.index("--model")+1] if "--model" in ARGS else "gpt-6.1-terra"; EFFORT = ARGS[ARGS.index("--effort")+1] if "--effort" in ARGS else "none"
ALL = "--all-channels" in ARGS   # 12-04: show every non-constant channel (no candidate cut, so no labelled channel is lost before the VLM sees it)
OUT = Z.HERE/("results/stage2_rca_all_20261204" if ALL else "results/stage2_rca_20261204"); IMG = OUT/"images"; RUNS = OUT/"runs"/f"{MODEL}_{EFFORT}"
CTX, MAX_PTS, PER_PAGE, TOP = 4, 400, 8, 10   # context = 4 interval lengths (>= 400 ticks) on each side; <= 400 drawn points; 8 rows per page; 10 indices per channel


def view(T, a, b):
    L = b-a; pad = max(CTX*L, 400); lo, hi = max(0, a-pad), min(T, b+pad); step = max(1, math.ceil((hi-lo)/MAX_PTS)); n = math.ceil((hi-lo)/step)
    return lo, hi, step, n, (a-lo)//step, math.ceil((b-lo)/step)


def draw(items, ia, ib, n, path):
    """One row per channel, all rows on the same x axis (aligned in time)."""
    W, RH, L, R, TOPM, BOT = 1400, 120, 60, 12, 20, 22; im = Image.new("RGB", (W, RH*len(items)), "white"); d = ImageDraw.Draw(im, "RGBA")
    for k, (c, v) in enumerate(items):
        oy = k*RH; x0, x1, y0, y1 = L, W-R, oy+TOPM, oy+RH-BOT; lo_, hi_ = float(v.min()), float(v.max()); hi_ = hi_ if hi_-lo_ > 1e-9 else lo_+1e-3
        X = lambda i: x0+(x1-x0)*i/max(n-1, 1); Y = lambda u: y1-(y1-y0)*(u-lo_)/(hi_-lo_)
        d.rectangle([X(ia), y0, X(max(ia, ib-1)), y1], fill=(255, 165, 0, 70)); d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
        d.line([(X(i), Y(u)) for i, u in enumerate(v)], fill=(31, 119, 180), width=2)
        for i in range(0, n, 25): d.line([(X(i), y1), (X(i), y1+3)], fill=(80, 80, 80)); d.text((X(i), y1+4), str(i), fill="black", font=Z.SMALL, anchor="mt")
        d.text((4, y0), f"{hi_:.3f}", fill="black", font=Z.SMALL); d.text((4, y1-12), f"{lo_:.3f}", fill="black", font=Z.SMALL); d.text((x0, oy+3), f"ch{c}", fill="black", font=Z.FONT)
    im.save(path)


def robust_z(v, ia, ib):
    """Value vs the channel's own level OUTSIDE the band (median / MAD), per drawn point."""
    out = np.r_[v[:ia], v[ib:]] if ib < len(v) or ia > 0 else v; med = np.median(out); s = 1.4826*np.median(np.abs(out-med))
    return (v-med)/max(s, Z.FLOOR)


def prompt(ids, txt, n, step, ia, ib, npages):
    return f"""You are helping an operator find the root-cause channels of an anomaly in one server: the channels in which the anomaly shows.

## Figures
{npages} figure(s), one row per candidate channel ({len(ids)} channels; row title = channel id; row order means nothing). All rows share the same x axis: index 0–{n-1}, 1 index = {step} tick(s). Each row is the channel's raw value over a long stretch around the event, scaled to its own min–max (printed at the left).
Orange band (indices {ia}–{ib-1}): the anomaly interval found by a detector.

## Largest departures from each channel's usual level in its row: (index, robust z)
{txt}

## Task
Compare the channels with one another. For each, judge how clearly the anomaly shows in it: a change at or around the orange band that stands out from the channel's own behaviour elsewhere in its row. A pattern that also appears elsewhere in the row is weaker evidence. Usually only some of the candidates are root-cause channels.
- observation: one sentence: what changes in this channel around the band (shape and indices), or "no clear change".
- score: 0–100, how clearly the anomaly shows in this channel, relative to the other candidates.
Candidate channels: {ids}"""


def schema(ids):
    jd = {"type": "object", "additionalProperties": False, "required": ["observation", "score"], "properties": {"observation": {"type": "string"}, "score": {"type": "integer"}}}
    return {"type": "json_schema", "json_schema": {"name": "rca", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": ["channels"], "properties": {
        "channels": {"type": "object", "additionalProperties": False, "required": [str(c) for c in ids], "properties": {str(c): jd for c in ids}}}}}}


def windows():
    W = json.load(open(Z.HERE/"results/stage2_en_clean_20261204/windows.json", encoding="utf-8"))   # same candidates as every stage2_zs run
    if ALL:
        live = {m: [int(c) for c in np.flatnonzero(np.loadtxt(Z.DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2).std(0) > 1e-12)] for m in {w["entity"] for w in W}}
        for w in W: w["candidates"] = live[w["entity"]]
    return W


def selected(W):
    return [W[i] for i in sorted(np.random.default_rng(0).choice(len(W), PILOT, replace=False))] if PILOT else W   # the same seeded sample as stage2_zs


def prepare():
    IMG.mkdir(parents=True, exist_ok=True); out = []; cache = {}
    for w in selected(windows()):
        m = w["entity"]
        if m not in cache: cache[m] = np.loadtxt(Z.DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2)
        te = cache[m]; T = len(te); a, b = w["start"], w["end"]; lo, hi, step, n, ia, ib = view(T, a, b); items, lines = [], []
        for c in w["candidates"]:
            x = te[lo:hi, c]; med = np.full_like(x, np.median(x)); v = Z.blocks(x, med, step); rz = robust_z(v, ia, ib); top = np.sort(np.argsort(-np.abs(rz))[:TOP])
            items.append((c, v)); lines.append(f"ch{c}: "+", ".join(f"({k}, {rz[k]:+.1f})" for k in top))
        pages = [items[k:k+PER_PAGE] for k in range(0, len(items), PER_PAGE)]; paths = []
        for p, it in enumerate(pages, 1): path = IMG/f"{m}_iv{w['interval']}_p{p}.png"; draw(it, ia, ib, n, path); paths.append(path.name)
        out.append(dict(entity=m, interval=w["interval"], start=a, end=b, lo=lo, step=step, n=n, candidates=w["candidates"], images=paths,
                        prompt=prompt(w["candidates"], "\n".join(lines), n, step, ia, ib, len(pages))))
    json.dump(out, open(OUT/"windows.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0); print(len(out), "intervals prepared")


def run():
    from dotenv import load_dotenv; from openai import OpenAI
    load_dotenv(Z.HERE.parents[1]/".env", override=True); client = OpenAI(max_retries=4, timeout=300); RUNS.mkdir(parents=True, exist_ok=True); cost = 0.
    for w in json.load(open(OUT/"windows.json", encoding="utf-8")):
        tgt = RUNS/f"{w['entity']}_iv{w['interval']}.json"
        if tgt.exists(): continue
        content = [{"type": "text", "text": w["prompt"]}]+[{"type": "image_url", "image_url": {"url": "data:image/png;base64,"+base64.b64encode((IMG/p).read_bytes()).decode(), "detail": "original"}} for p in w["images"]]
        r = client.chat.completions.create(model=MODEL, response_format=schema(w["candidates"]), messages=[{"role": "user", "content": content}], reasoning_effort=EFFORT, max_completion_tokens=16000)
        d = json.loads(r.choices[0].message.content); u = r.usage; pin, pout = Z.PRICE[MODEL]; cost += u.prompt_tokens*pin+u.completion_tokens*pout
        json.dump(dict(model=r.model, effort=EFFORT, window={k: v for k, v in w.items() if k != "prompt"}, response=d, usage=u.model_dump()), open(tgt, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(w["entity"], w["interval"], {c: v["score"] for c, v in d["channels"].items()}, f"${cost:.2f}", flush=True)


def evaluate():
    """The pre-registered comparison (results/stage2_protocol_20261204/preregistration.md). Orders over all channels at a labelled tick t:
    raw rz peak = |x - median| / MAD of the raw test series, peak over the interval (the strongest floor); Stage1 Z = Z_c(t); Stage1 peak = peak Z_c over the interval;
    VLM = candidates by VLM score (ties by Z_c(t)), then the rest by Z_c(t). Tick-weighted and event-weighted means, bootstrap over events; all and ambiguous events.
    Also the per-interval AUC of the VLM score vs peak Z among candidates, and their Spearman (low = new information)."""
    from scipy.stats import spearmanr, rankdata
    from sklearn.metrics import roc_auc_score
    W = [w for w in json.load(open(OUT/"windows.json", encoding="utf-8")) if (RUNS/f"{w['entity']}_iv{w['interval']}.json").exists()]
    amb = {tuple(x) for x in json.load(open(Z.HERE/"results/stage2_protocol_20261204/ambiguous_events.json"))["ambiguous"]}
    K = ("raw rz peak", "Stage1 Z", "Stage1 peak", "VLM", "VLM+rz fused"); ev, aucs, auz, aur, rho, rhr, cache = [], [], [], [], [], [], {}
    for w in W:
        m, i, a, b, C = w["entity"], w["interval"], w["start"], w["end"], w["candidates"]
        if m not in cache:
            r = Z.stage1(m); te = np.loadtxt(Z.DATA/"test"/f"{m}.txt", delimiter=",", ndmin=2); y = np.loadtxt(Z.DATA/"test_label"/f"{m}.txt", delimiter=",") > 0
            T = min(len(y), len(r["mask"]), len(te)); te = te[:T]; med = np.median(te, 0); s = 1.4826*np.median(np.abs(te-med), 0)
            R = np.where(te.std(0) > 1e-12, np.abs(te-med)/np.maximum(s, Z.FLOOR), -1e9)
            cache[m] = (np.where(np.isfinite(r["Z"][:T]), r["Z"][:T], -1e9), R, y[:T], Z.gt_channel_map(m, T))
        Zf, R, y, gts = cache[m]; sc = np.array([json.load(open(RUNS/f"{m}_iv{i}.json", encoding="utf-8"))["response"]["channels"][str(c)]["score"] for c in C], float)
        pk = Zf[a:b].max(0); Rp = R[a:b].max(0); G = set().union(*[gts[t] for t in range(a, b) if y[t] and gts[t]] or [set()]); lab = [int(c in G) for c in C]
        if 0 < sum(lab) < len(lab): aucs.append(roc_auc_score(lab, sc)); auz.append(roc_auc_score(lab, pk[C]))
        if 0 < sum(lab) < len(lab): aur.append(roc_auc_score(lab, Rp[C]))
        if np.ptp(sc) > 0: rho.append(spearmanr(sc, pk[C])[0]); rhr.append(spearmanr(sc, Rp[C])[0])
        ticks = [t for t in range(a, b) if y[t] and gts[t]]
        if not ticks: continue
        e = {k: [] for k in K}
        for t in ticks:
            bo = np.zeros(len(pk)); bo[C] = 1+sc; bf = np.zeros(len(pk)); bf[C] = 1+rankdata(sc)+rankdata(Rp[C])
            for k, S in zip(K, (Rp, Zf[t], pk, Zf[t]+1e9*bo, Rp+1e9*bf)):
                o = list(np.argsort(-S, kind="stable")); g = gts[t]; e[k].append((Z.hit(o, g, 100), Z.hit(o, g, 150), Z.ndcg5(o, g)))
        ev.append(dict(key=(m, i), n=len(ticks), res={k: np.array(v) for k, v in e.items()}))
    rng = np.random.default_rng(0)
    for name, E in (("all", ev), ("ambiguous", [e for e in ev if e["key"] in amb])):
        print(f"\n## {name}: {len(E)} events, {sum(e['n'] for e in E)} ticks   (HR@100 / HR@150 / NDCG@5)")
        for wname, f in (("tick-weighted", lambda e, k: e["res"][k].sum(0)), ("event-weighted", lambda e, k: e["res"][k].mean(0))):
            nn = np.array([e["n"] if wname == "tick-weighted" else 1 for e in E], float); V = {k: np.array([f(e, k) for e in E]) for k in K}
            print(f"  {wname}"); [print(f"    {k:12s} " + " / ".join(f"{x:.3f}" for x in V[k].sum(0)/nn.sum())) for k in K]
            idx = rng.integers(0, len(E), (2000, len(E)))
            for cmp, ref in (("VLM", "raw rz peak"), ("VLM", "Stage1 peak"), ("VLM+rz fused", "raw rz peak")):
                d = V[cmp]-V[ref]; B = np.array([d[j].sum(0)/nn[j].sum() for j in idx])
                print(f"    {cmp} - {ref:11s} " + "  ".join(f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]" for x, lo, hi in zip(d.sum(0)/nn.sum(), np.quantile(B, .025, 0), np.quantile(B, .975, 0))))
    print(f"\nper-interval channel AUC among candidates: VLM score {np.mean(aucs):.3f} vs Stage1 peak Z {np.mean(auz):.3f} vs raw rz peak {np.mean(aur):.3f} (n={len(aucs)}); Spearman(VLM, peak Z) {np.mean(rho):.2f}, (VLM, raw rz peak) {np.mean(rhr):.2f}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if CMD == "prepare": prepare()
    elif CMD == "run":
        if "--execute" not in ARGS: sys.exit("paid API calls: add --execute")
        run()
    elif CMD == "eval": evaluate()
