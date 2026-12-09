"""Phase 1 regression gate: replay recorded dev-preset scans with the current code and require every finding's value
and confidence to equal the stored report's (written by the pre-v1.0 code that made the scan).

Fixtures: tests/fixtures/dev_runs/<run_id>/{traces.jsonl, report.json, meta.json}
  - the five probe-v2 scans in docs/results/ (default, no_reranker, minilm, nomic, small_llm): baseline, retrieval
    (llm was gated until probe v4 added the size range, DECISIONS 54/59: all five llm rows changed by design)
  - three probe-v3 context scans (2026-12-04): context
The chaos probe can't be replayed (it needs live faults) and the v2 scans' context findings came from the v2 context
probe, which v3 replaced, so those are not gated. Settings come from targets/compliance-copilot.yaml.

Usage: python scripts/regression_gate.py [--out docs/results/v1.0/regression_gate.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xray.probes.base import discover  # noqa: E402
from xray.runner import run_scan  # noqa: E402
from xray.target import load_target  # noqa: E402
from xray.trace import TraceStore  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "dev_runs"
GATED = {  # run_id -> probes whose findings must replay identically
    "20261129-035946-072306": ["baseline", "retrieval"],
    "20261129-043755-b0f1c5": ["baseline", "retrieval"],
    "20261129-051453-a7e864": ["baseline", "retrieval"],
    "20261129-052910-662819": ["baseline", "retrieval"],
    "20261129-054838-960e9c": ["baseline", "retrieval"],
    "20261204-202539-74ede7": ["context"],
    "20261204-202731-70210e": ["context"],
    "20261204-203048-50e7ed": ["context"],
}


def stored_by_probe(run: Path) -> dict[str, list[dict]]:
    """Stored findings grouped by the probe that made them (the probe of their evidence traces)."""
    probe_of = {t["trace_id"]: t["probe"] for t in TraceStore.load(run)}
    out: dict[str, list[dict]] = {}
    for f in json.loads((run / "report.json").read_text(encoding="utf-8"))["findings"]:
        probes = {probe_of.get(e) for e in f["evidence"]}
        if len(probes) == 1:
            out.setdefault(probes.pop(), []).append(f)
    return out


def gate() -> dict:
    _, s = load_target(ROOT / "targets" / "compliance-copilot.yaml")
    probes = discover()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        s = s.model_copy(update={"runs_dir": Path(tmp)})
        for run_id, names in GATED.items():
            run = FIXTURES / run_id
            stored = stored_by_probe(run)
            for n in names:
                rep = asyncio.run(run_scan(s, [n], replay=run_id, recorded=TraceStore.load(run)))
                props = set(probes[n].properties_targeted)
                new = [(f.property, f.value, f.confidence) for f in rep.findings if f.method != "none" and f.property in props]
                old = [(f["property"], f["value"], f["confidence"]) for f in stored.get(n, [])]
                # JSON round trip so tuples/lists compare the way they were stored
                new, old = json.loads(json.dumps(new)), json.loads(json.dumps(old))
                rows.append({"run_id": run_id, "probe": n, "match": new == old, "findings": len(old),
                             **({} if new == old else {"stored": old, "replayed": new})})
    return {"passed": all(r["match"] for r in rows), "checked": len(rows), "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "v1.0" / "regression_gate.json")
    out = ap.parse_args().out
    res = gate()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for r in res["rows"]:
        print(f"{r['run_id']} {r['probe']:9} {'MATCH' if r['match'] else 'DIFF'} ({r['findings']} findings)")
    print("PASSED" if res["passed"] else "FAILED", f"-> {out}")
    sys.exit(0 if res["passed"] else 1)
