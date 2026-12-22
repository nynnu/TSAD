"""Stage2 evaluation protocol and floor baselines (no API, labels only for scoring). 12-04.
Why: a terra pilot looked far better than Stage1 only because Stage1 was ranked per tick; ranking by the interval peak of the same Z did as well.
So every Stage2 claim is read against floors, under two protocols:
  standard  every labelled anomaly tick of the 17 machines, score at that tick only (comparable in kind to the trained papers' HitRate@P%)
  event     the Stage1-detected intervals, their labelled ticks (post-hoc diagnosis of a detected event; peak over the interval allowed)
Floors: random (analytic expectation), raw robust z (|x - median| / MAD over the test series), Stage1 Z at the tick, Stage1 Z peak over the interval.
Lift = (HR - random) / (1 - random). Averages are tick-weighted (as the papers) and event-weighted (one vote per event, so one long event cannot dominate).
Ambiguous events (label-free, fixed BEFORE any new VLM run): the coefficient of variation of the candidates' peak Z is below its median over events,
i.e. magnitude does not separate the candidates; this is where shape or context evidence would have to add something.
  python stage2_protocol.py"""

import json

import numpy as np

import common as Z
from stage1 import segments as runs

OUT = Z.HERE / "protocol"
OUT.mkdir(parents=True, exist_ok=True)
Q = ("h100", "h150", "n5")


def metrics(S, g):
    o = list(np.argsort(-S, kind="stable"))
    return Z.hit(o, g, 100), Z.hit(o, g, 150), Z.ndcg5(o, g)


def rand(N, g):
    k = lambda p: min(int(p / 100 * len(g)), N)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(5, len(g))))
    return (
        k(100) / N,
        k(150) / N,
        sum((len(g) / N) / np.log2(i + 2) for i in range(5)) / idcg,
    )


def raw_rz(te):
    med = np.median(te, 0)
    s = 1.4826 * np.median(np.abs(te - med), 0)
    ok = te.std(0) > 1e-12
    return np.where(ok, np.abs(te - med) / np.maximum(s, Z.FLOOR), -1e9)


std = {k: [] for k in ("random", "raw rz", "Stage1 Z")}
ev = []  # ev: one dict per event with per-method lists
for m in Z.MACHINES:
    r = Z.stage1(m)
    te = np.loadtxt(Z.DATA / "test" / f"{m}.txt", delimiter=",", ndmin=2)
    y = np.loadtxt(Z.DATA / "test_label" / f"{m}.txt", delimiter=",") > 0
    T = min(len(te), len(r["mask"]))
    te, y = te[:T], y[:T]
    gts = Z.gt_channel_map(m, T)
    N = te.shape[1]
    Zf = np.where(np.isfinite(r["Z"][:T]), r["Z"][:T], -1e9)
    R = raw_rz(te)
    for t in range(T):
        if y[t] and gts[t]:
            std["random"].append(rand(N, gts[t]))
            std["raw rz"].append(metrics(R[t], gts[t]))
            std["Stage1 Z"].append(metrics(Zf[t], gts[t]))
    for i, (a, b) in enumerate(runs(r["mask"][:T].astype(bool)), 1):
        a, b = int(a), int(b)
        ticks = [t for t in range(a, b) if y[t] and gts[t]]
        if not ticks:
            continue
        # Original candidate subset used only to define the ambiguity split.
        pk = Zf[a:b].max(0)
        order = [
            int(c) for c in np.argsort(-pk, kind="stable") if te[:, c].std() > 1e-12
        ]
        C = sorted([c for c in order if pk[c] >= 2.33][:16])
        if len(C) < 3:
            C = sorted(order[:3])
        pc = pk[C]
        Rp = R[a:b].max(0)
        e = dict(
            m=m,
            iv=i,
            ticks=len(ticks),
            cv=float(pc.std() / max(pc.mean(), 1e-9)),
            res={k: [] for k in ("random", "raw rz peak", "Stage1 Z", "Stage1 peak")},
        )
        for t in ticks:
            g = gts[t]
            e["res"]["random"].append(rand(N, g))
            e["res"]["raw rz peak"].append(metrics(Rp, g))
            e["res"]["Stage1 Z"].append(metrics(Zf[t], g))
            e["res"]["Stage1 peak"].append(metrics(pk, g))
        ev.append(e)

amb_cut = float(np.median([e["cv"] for e in ev]))
for e in ev:
    e["ambiguous"] = e["cv"] < amb_cut


def table(rows_by_method, rand_key="random"):
    """rows_by_method: method -> list of (h100, h150, n5) per tick, or per event (already averaged)."""
    base = np.mean(rows_by_method[rand_key], 0)
    out = {}
    for k, v in rows_by_method.items():
        mu = np.mean(v, 0)
        out[k] = {q: round(float(x), 3) for q, x in zip(Q, mu)} | {
            f"lift {q}": round(float((x - b0) / (1 - b0)), 3)
            for q, x, b0 in zip(Q, mu, base)
        }
    return out


def event_tables(E):
    tick = {k: [x for e in E for x in e["res"][k]] for k in E[0]["res"]}
    per_event = {k: [np.mean(e["res"][k], 0) for e in E] for k in E[0]["res"]}
    return {
        "tick-weighted": table(tick),
        "event-weighted": table(per_event),
        "events": len(E),
        "ticks": sum(e["ticks"] for e in E),
    }


res = {
    "standard (all labelled ticks, score at the tick)": table(std)
    | {"ticks": len(std["random"])},
    "event (Stage1 intervals)": event_tables(ev),
    f"event, ambiguous (cv < {amb_cut:.3f})": event_tables(
        [e for e in ev if e["ambiguous"]]
    ),
    "event, clear": event_tables([e for e in ev if not e["ambiguous"]]),
}
(OUT / "protocol.json").write_text(json.dumps(res, indent=1))
json.dump(
    {
        "cv_cut": amb_cut,
        "ambiguous": [[e["m"], e["iv"]] for e in ev if e["ambiguous"]],
        "clear": [[e["m"], e["iv"]] for e in ev if not e["ambiguous"]],
    },
    open(OUT / "ambiguous_events.json", "w"),
    indent=0,
)


def show(name, tb):
    print(f"\n## {name}")
    for k, v in tb.items():
        if isinstance(v, dict) and "h100" not in v:
            show(f"{name} / {k}", v)
            continue
        if isinstance(v, dict):
            print(
                f"  {k:12s} "
                + "  ".join(f"{q} {v[q]:.3f} (lift {v['lift ' + q]:+.3f})" for q in Q)
            )
        else:
            print(f"  {k}: {v}")


for k, v in res.items():
    show(k, v)
