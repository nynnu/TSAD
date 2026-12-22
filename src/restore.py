"""Restore the published SMD predictions from the original commit without API calls."""

import json
import subprocess
from pathlib import Path

from stage1 import OUT, ROOT

REV = "a865331b8b75ef66256f0a7aa7a4d052da9f933d"
BASE = "VLM4TS/experiments/analysis/results/"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def restore():
    paths = {
        "stage2_zs_20261130/stage1": "stage1/SMD",
        "stage2_rca_all_20261204/runs": "stage2/runs",
    }
    if (OUT / "stage2").exists():
        raise SystemExit("Choose an unused TSAD_OUTPUT directory.")
    files = []
    for source, target in paths.items():
        prefix = BASE + source + "/"
        for name in (
            git("ls-tree", "-r", "--name-only", REV, "--", prefix).decode().splitlines()
        ):
            files.append((name, OUT / target / Path(name).relative_to(prefix)))
    if len(files) != 255:
        raise SystemExit(
            "Expected 17 score files and 238 VLM responses. Check the archive revision."
        )
    if any(p.exists() for _, p in files):
        raise SystemExit(
            "Existing predictions found. Choose a fresh TSAD_OUTPUT directory."
        )
    for name, p in files:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(git("show", REV + ":" + name))
    responses = sorted((OUT / "stage2/runs").glob("*/*.json"))
    windows = [json.loads(p.read_text(encoding="utf-8"))["window"] for p in responses]
    windows.sort(key=lambda w: (w["entity"], w["interval"]))
    (OUT / "stage2/windows.json").write_text(json.dumps(windows), encoding="utf-8")
    print("Restored 17 Stage 1 files and 238 Stage 2 responses.")


if __name__ == "__main__":
    restore()
