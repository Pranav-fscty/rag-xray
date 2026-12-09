"""Replay gate: replay every run in docs/results/v1.0/runs.json (from its committed copy in docs/results/v1.0/runs/)
and the pre-v1.0 dev fixtures (tests/fixtures/dev_runs/) with the current code, offline, and compare every
finding's property, value, confidence and reason with the recorded baseline (docs/results/v1.0/replay.json).
The chaos probe is skipped: it needs live faults. Runs with PYTHONHASHSEED=0: the context probe breaks ties between
equal-length passages by set order, which depends on the string hash seed (RESULTS.md, Known issues), so without a
fixed seed a replay can pick another passage than the last one and miss its recorded reply. Runs without a target.yaml snapshot (pre-v1.0 code) replay with
targets/compliance-copilot.yaml, as the regression gate does.

Also reports, per run, whether the replay equals the stored report for the replayed probes (expected for v1.0
runs, except the two h3 llm cells changed by the v1.1 fix (DECISIONS 75); pre-v1.0 runs were made by older probe
versions, so they can differ by design).

Usage: python scripts/replay_gate.py            # compare with the baseline; exit 1 on any difference
       python scripts/replay_gate.py --write    # (re)write the baseline; only when a change is declared upfront
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from regression_gate import stored_by_probe  # noqa: E402

from xray.client import ReplayMiss  # noqa: E402
from xray.probes.base import discover  # noqa: E402
from xray.runner import run_scan  # noqa: E402
from xray.target import load_target  # noqa: E402
from xray.trace import TraceStore  # noqa: E402

V1 = ROOT / "docs" / "results" / "v1.0"
OUT = V1 / "replay.json"
CC = ROOT / "targets" / "compliance-copilot.yaml"


def sources() -> list[tuple[str, Path]]:
    runs = json.loads((V1 / "runs.json").read_text(encoding="utf-8"))
    out = [(r["run_id"], V1 / "runs" / r["run_id"]) for r in runs if r["valid"]]
    out += [(p.name, p) for p in sorted((ROOT / "tests" / "fixtures" / "dev_runs").iterdir()) if p.is_dir()]
    return out


def _rows(findings) -> list:
    rows = [[f["property"], f["value"], f["confidence"], f.get("reason")] for f in findings]
    return sorted(json.loads(json.dumps(rows)), key=json.dumps)


def replay_one(run_id: str, src: Path, tmp: Path) -> dict:
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8")) if (src / "meta.json").exists() else {}
    if (src / "target.yaml").exists():
        _, s = load_target(src / "target.yaml", ROOT / meta.get("target_dir", "targets"))
    else:
        _, s = load_target(CC)
    s = s.model_copy(update={"runs_dir": tmp})
    names = [n for n in (meta.get("probes") or discover()) if n != "chaos"]
    recorded = TraceStore.load(src)
    found, missed = [], []
    for n in names:  # one probe at a time: an older probe version asked other questions, so it may not replay
        try:
            rep = asyncio.run(run_scan(s, [n], replay=run_id, recorded=recorded))
        except ReplayMiss:
            missed.append(n)
            continue
        props = set(discover()[n].properties_targeted)
        found += [f.model_dump() for f in rep.findings if f.property in props and f.reason != "probe_not_run"]
    stored = stored_by_probe(src)
    old = _rows([f for n in names if n not in missed for f in stored.get(n, [])])
    return {"probes": names, "replay_miss": missed, "findings": _rows(found), "matches_stored": _rows(found) == old}


def run_all() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        return {rid: replay_one(rid, src, Path(tmp)) for rid, src in sources()}


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":  # the context probe orders tied passages by set order (str hash):
        sys.exit(subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"}))  # pin it
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    res = run_all()
    if a.write:
        OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {OUT} ({len(res)} runs)")
    base = json.loads(OUT.read_text(encoding="utf-8"))
    def key(r: dict) -> list:
        return [r.get("findings"), r.get("replay_miss")]
    diffs = [rid for rid in set(base) | set(res) if key(base.get(rid, {})) != key(res.get(rid, {}))]
    for rid in sorted(res):
        print(f"{rid} {'SAME' if rid not in diffs else 'DIFF'} stored={'match' if res[rid]['matches_stored'] else 'differs'}"
              f" miss={res[rid]['replay_miss']}")
    for rid in sorted(diffs):
        print("DIFF", rid, json.dumps({"baseline": base.get(rid, {}).get("findings"), "now": res.get(rid, {}).get("findings")})[:3000])
    print(f"{len(res)} runs replayed; {len(diffs)} differ from the baseline")
    sys.exit(1 if diffs else 0)
