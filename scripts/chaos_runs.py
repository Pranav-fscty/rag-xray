"""Every committed run with fault windows, with where its files are and which preset it scanned. Shared by
scripts/chaos_inventory.py and scripts/resilience_report.py.

- v1.0 evaluation: every valid run in docs/results/v1.0/runs.json (dev and held-out, v1.0 and pre-v1.0 code).
- probe-v2 dev scans (2026-11-29): faults in docs/results/<preset>/faults.jsonl, traces in tests/fixtures/dev_runs/.
- phase-b scans of opaque variants v1-v5 (2026-11-21): docs/results/phase-b/runs/ (DECISIONS 80).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xray.config import Settings  # noqa: E402
from xray.resilience import timeline  # noqa: E402
from xray.target import load_target  # noqa: E402

CC = ROOT / "targets" / "compliance-copilot.yaml"
PROBE_V2 = ("default", "no_reranker", "minilm", "nomic", "small_llm")


@dataclass
class ChaosRun:
    run_id: str
    preset: str      # dev preset, held-out preset (h1-h4) or "phase-b v1".."phase-b v5"
    group: str       # "v1.0 dev" | "v1.0 held-out" | "pre-v1.0 held-out" | "probe-v2 dev" | "phase-b"
    faults: Path
    traces: Path
    target: Path     # the target file the run used (its own snapshot if there is one)
    target_dir: Path

    @property
    def settings(self) -> Settings:
        return _settings(self.target, self.target_dir)

    def timeline(self) -> timeline.Timeline:
        return timeline.load(self.faults, self.traces, self.settings)


@cache
def _settings(target: Path, target_dir: Path) -> Settings:
    return load_target(target, target_dir)[1]


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def runs() -> list[ChaosRun]:
    out = []
    v1 = ROOT / "docs" / "results" / "v1.0"
    for r in json.loads((v1 / "runs.json").read_text(encoding="utf-8")):
        d = v1 / "runs" / r["run_id"]
        if not r["valid"] or not (d / "faults.jsonl").exists():
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        own = d / "target.yaml"
        group = ("v1.0 " if r["code"] == "v1.0" else "pre-v1.0 ") + ("dev" if r["split"] == "dev" else "held-out")
        out.append(ChaosRun(r["run_id"], r["preset"], group, d / "faults.jsonl", d / "traces.jsonl",
                            own if own.exists() else CC, ROOT / meta.get("target_dir", "targets") if own.exists()
                            else CC.parent))
    for p in PROBE_V2:
        rid = json.loads((ROOT / "docs" / "results" / p / "report.json").read_text(encoding="utf-8"))["run_id"]
        out.append(ChaosRun(rid, p, "probe-v2 dev", ROOT / "docs" / "results" / p / "faults.jsonl",
                            ROOT / "tests" / "fixtures" / "dev_runs" / rid / "traces.jsonl", CC, CC.parent))
    pb = ROOT / "docs" / "results" / "phase-b"
    for r in json.loads((pb / "runs.json").read_text(encoding="utf-8")):
        if r["valid"]:
            d = pb / "runs" / r["run_id"]
            out.append(ChaosRun(r["run_id"], f"phase-b {r['variant']}", "phase-b", d / "faults.jsonl",
                                d / "traces.jsonl", CC, CC.parent))
    return out
