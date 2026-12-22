"""Step 4 (no API, no labels): are the VLM's one-sentence observations true of the data it was shown?
For each candidate channel of each stage2_rca run, the drawn series is rebuilt exactly as in stage2_rca.prepare and its robust z (vs the channel outside the band)
is checked against the sentence:
  change claim   "no clear change" vs any described change; threshold-free AUC of max |robust z| in the band (wider by 10 % of the row) for "change"
  direction      sentences with only rise words or only fall words; does the sign of the largest |robust z| in the band agree?
  indices        numbers in the sentence that are valid row indices; share that lie in the band (wider by 10 % of the row)
  python explain.py [--model gpt-6.1-terra] [--effort none]"""

import json
import re

import numpy as np
from sklearn.metrics import roc_auc_score

import stage2 as S

S.configure(command=False)
UP = re.compile(
    r"\b(ris\w*|rose|increas\w*|spik\w*|jump\w*|surg\w*|climb\w*|up|higher|peak\w*|elevat\w*|step[- ]up)\b",
    re.IGNORECASE,
)
DOWN = re.compile(
    r"\b(drop\w*|decreas\w*|fall\w*|fell|dip\w*|declin\w*|down|lower\w*|plung\w*|collaps\w*|step[- ]down)\b",
    re.IGNORECASE,
)
NONE = re.compile(r"no (clear|obvious|notable|significant) change", re.IGNORECASE)
rows, cache = [], {}
for w in json.load(open(S.OUT / "windows.json", encoding="utf-8")):
    f = S.RUNS / f"{w['entity']}_iv{w['interval']}.json"
    if not f.exists():
        continue
    m = w["entity"]
    if m not in cache:
        cache[m] = np.loadtxt(S.Z.DATA / "test" / f"{m}.txt", delimiter=",", ndmin=2)
    te = cache[m]
    lo, hi, step, n, ia, ib = S.view(len(te), w["start"], w["end"])
    pad = max(1, n // 10)
    A, B = max(0, ia - pad), min(n, ib + pad)
    resp = json.load(open(f, encoding="utf-8"))["response"]["channels"]
    for c in w["candidates"]:
        x = te[lo:hi, c]
        v = S.Z.blocks(x, np.full_like(x, np.median(x)), step)
        rz = S.robust_z(v, ia, ib)
        k = A + int(np.argmax(np.abs(rz[A:B])))
        o = resp[str(c)]["observation"]
        nums = [int(u) for u in re.findall(r"\b\d+\b", o) if int(u) < n]
        rows.append(
            dict(
                m=m,
                iv=w["interval"],
                c=c,
                obs=o,
                score=resp[str(c)]["score"],
                none=bool(NONE.search(o)),
                up=bool(UP.search(o)),
                down=bool(DOWN.search(o)),
                maxz=float(abs(rz[k])),
                sign=int(np.sign(rz[k])),
                idx_in=[A <= u < B for u in nums],
            )
        )

ch = [r for r in rows if not r["none"]]
no = [r for r in rows if r["none"]]
out = {"channels": len(rows), "said no clear change": len(no)}
if no and ch:
    out["AUC(max|rz| in band -> said change)"] = round(
        roc_auc_score([0] * len(no) + [1] * len(ch), [r["maxz"] for r in no + ch]), 3
    )
out["median max|rz| in band: said change / said none"] = [
    round(float(np.median([r["maxz"] for r in ch])), 2) if ch else None,
    round(float(np.median([r["maxz"] for r in no])), 2) if no else None,
]
d = [r for r in ch if r["up"] != r["down"]]
out["direction claims"] = len(d)
out["direction agrees with largest |rz| in band"] = (
    round(float(np.mean([(1 if r["up"] else -1) == r["sign"] for r in d])), 3)
    if d
    else None
)
I = [b for r in rows for b in r["idx_in"]]
out["index mentions"] = len(I)
out["share of mentioned indices in band (+-10 %)"] = (
    round(float(np.mean(I)), 3) if I else None
)
print(json.dumps(out, indent=1))
(S.OUT / f"explain_check_{S.MODEL}_{S.EFFORT}.json").write_text(
    json.dumps(out, indent=1)
)
bad = sorted(
    [r for r in d if (1 if r["up"] else -1) != r["sign"]], key=lambda r: -r["maxz"]
)[:8]
for r in bad:
    print(
        f"  mismatch {r['m']} iv{r['iv']} ch{r['c']} max|rz| {r['maxz']:.1f} sign {r['sign']:+d}: {r['obs']}"
    )
