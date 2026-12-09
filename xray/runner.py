"""One scan = the chosen probes against one target. Writes runs/<run_id>/{meta.json, traces.jsonl, report.json}.
Used by `xray probe` and by the server."""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from xray.client import XrayClient
from xray.config import Settings
from xray.findings import Finding, Report, merge_duplicates
from xray.probes.base import discover
from xray.trace import TraceStore, new_run_id

Event = dict
OnEvent = Callable[[Event], None]


class _NotifyingStore(TraceStore):
    """TraceStore that also reports each final request attempt as a progress event."""

    def __init__(self, run_dir: Path, on_event: OnEvent):
        super().__init__(run_dir)
        self.on_event = on_event

    def write(self, rec: dict) -> None:
        super().write(rec)
        if rec.get("final", True):
            self.on_event({"type": "request", "probe": rec["probe"], "status": rec["status"],
                           "latency_s": rec["latency_s"], "fault_id": rec.get("fault_id")})


def check_probes(names: list[str] | None) -> list[str]:
    probes = discover()
    names = list(names or sorted(n for n in probes if not n.startswith("_")))
    # fault probes last: they confirm or rule out the findings of the probes before them (client.findings)
    names.sort(key=lambda n: (getattr(probes.get(n), "needs_faults", False), getattr(probes.get(n), "order", 0)))
    if unknown := set(names) - set(probes):
        raise ValueError(f"unknown probe(s) {sorted(unknown)}; available: {sorted(probes)}")
    return names


def missing(findings: list[Finding], names: list[str], probes: dict, s: Settings) -> list[Finding]:
    """A null finding with a reason for every property no probe reported, so the report says why it's absent."""
    have = {f.property for f in findings}
    out = []
    for prop in dict.fromkeys(p for n, cls in probes.items() if not n.startswith("_") for p in cls.properties_targeted):
        if prop in have:
            continue
        ran = [n for n in names if prop in probes[n].properties_targeted]
        why = ("probe_not_run" if not ran else
               "faults_disabled" if all(getattr(probes[n], "needs_faults", False) for n in ran) and not s.faults.enabled
               else "not_reported")
        out.append(Finding(property=prop, value=None, confidence=0, method="none", evidence=[], reason=why,
                           notes=f"no finding for {prop}; probes run that target it: {ran or 'none'}"))
    return out


def read_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


async def run_scan(s: Settings, names: list[str] | None = None, *, run_id: str | None = None, use_cache: bool = True,
                   replay: str | None = None, label: str | None = None, manifest: str | None = None,
                   on_event: OnEvent | None = None, transport: httpx.AsyncBaseTransport | None = None,
                   allow_faults: bool = False, target_yaml: str | None = None,
                   recorded: list[dict] | None = None, target_dir: Path | None = None) -> Report:
    """Faults run only if the config enables them AND the operator allowed them for this scan (allow_faults).
    target_yaml: the target config text, saved as runs/<id>/target.yaml so the run can be replayed with it."""
    if s.faults.enabled and not allow_faults:
        s = s.model_copy(update={"faults": s.faults.model_copy(update={"enabled": False})})
    names = check_probes(names)
    probes = discover()
    run_id = run_id or new_run_id()
    run_dir = s.runs_dir / run_id
    emit = on_event or (lambda e: None)
    store = _NotifyingStore(run_dir, emit) if on_event else TraceStore(run_dir)
    (run_dir / "meta.json").write_text(json.dumps(
        {"run_id": run_id, "target": s.target_url, "target_name": s.target_name, "probes": names, "label": label,
         "manifest": manifest, "faults_enabled": s.faults.enabled, "use_cache": use_cache,
         "target_dir": str(target_dir.resolve()) if target_dir else None,  # base of the config's relative paths
         "created_at": datetime.now(UTC).isoformat()}, indent=2), encoding="utf-8")
    if target_yaml is not None:
        (run_dir / "target.yaml").write_text(target_yaml, encoding="utf-8")
    if replay and recorded is None:
        recorded = TraceStore.load(s.runs_dir / replay)
    report = Report(target=s.target_url, run_id=run_id, started_at=datetime.now(UTC), replay_of=replay,
                    probe_versions={n: probes[n].version for n in names})
    async with XrayClient(s, store, use_cache=use_cache, replay=recorded, transport=transport) as c:
        c.findings = report.findings
        for i, n in enumerate(names):
            emit({"type": "probe_start", "probe": n, "index": i, "total": len(names)})
            found = await probes[n]().run(c)
            report.findings += found
            emit({"type": "probe_done", "probe": n, "findings": len(found)})
        if over := c.over_budget():
            emit({"type": "budget", "detail": over})
    report.findings += missing(report.findings, names, probes, s)
    report.findings = merge_duplicates(report.findings)  # one value per property, as the scorer picks it
    report.finished_at = datetime.now(UTC)
    report.save(run_dir)
    if s.faults.enabled and recorded is None:  # chaos ran live: resilience findings next to report.json
        from xray.resilience import write_run
        try:
            write_run(run_dir, s, label)
        except Exception as e:  # noqa: BLE001 - the scan is saved; a bad fault/trace line must not crash it
            emit({"type": "resilience_error", "detail": f"{type(e).__name__}: {e}"})
    return report
