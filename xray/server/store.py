"""Run index (SQLite via SQLModel) + reading a run's files. JSONL traces in runs/<id>/ stay the raw store;
the index only makes listing and filtering cheap and can be rebuilt from disk (sync_from_disk)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, select

from xray.config import Settings
from xray.runner import read_meta
from xray.scoring import score


class Run(SQLModel, table=True):
    id: str = Field(primary_key=True)
    status: str = "queued"            # queued | running | done | failed
    target_url: str
    label: str | None = None          # preset label, e.g. "baseline" or "reranker-on"
    probes: str = "[]"                # JSON list
    manifest: str | None = None       # file name inside server.manifests_dir
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    error: str | None = None
    findings: int = 0
    requests: int = 0
    accuracy: float | None = None
    points: float | None = None


def engine_for(s: Settings) -> Engine:
    s.server.db_path.parent.mkdir(parents=True, exist_ok=True)
    eng = create_engine(f"sqlite:///{s.server.db_path}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(eng)
    return eng


def manifest_file(s: Settings, name: str) -> Path:
    """Resolve a manifest name inside manifests_dir; anything else (absolute paths, '..') is rejected."""
    root = s.server.manifests_dir.resolve()
    p = (root / name).resolve()
    if not p.is_relative_to(root) or p.suffix != ".json" or not p.is_file():
        raise ValueError(f"manifest must be an existing .json file inside {s.server.manifests_dir}")
    return p


def list_manifests(s: Settings) -> list[str]:
    d = s.server.manifests_dir
    return sorted(p.name for p in d.glob("*.json")) if d.is_dir() else []


def load_report(s: Settings, run_id: str) -> dict | None:
    p = s.runs_dir / run_id / "report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_traces(s: Settings, run_id: str) -> list[dict]:
    p = s.runs_dir / run_id / "traces.jsonl"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_faults(s: Settings, run_id: str) -> list[dict]:
    p = s.runs_dir / run_id / "faults.jsonl"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_trace(s: Settings, trace_id: str, run_id: str | None = None) -> tuple[str, dict] | None:
    # shortcut: linear scan of traces.jsonl files (newest run first); add a trace index if runs grow past a few hundred
    dirs = [s.runs_dir / run_id] if run_id else sorted((d for d in s.runs_dir.iterdir() if d.is_dir()), reverse=True)
    for d in dirs:
        for t in load_traces(s, d.name):
            if t.get("trace_id") == trace_id:
                return d.name, t
    return None


def run_score(s: Settings, run: Run) -> dict | None:
    rep = load_report(s, run.id)
    if not (run.manifest and rep):
        return None
    manifest = json.loads(manifest_file(s, run.manifest).read_text(encoding="utf-8"))
    return score(rep, manifest)


def sync_from_disk(s: Settings, eng: Engine) -> None:
    """Index runs made by the CLI; mark runs a dead server left queued/running as failed."""
    with Session(eng) as db:
        for r in db.exec(select(Run).where(Run.status.in_(["queued", "running"]))):  # type: ignore[attr-defined]
            r.status, r.error = "failed", "interrupted (server stopped during the scan)"
            db.add(r)
        known = set(db.exec(select(Run.id)))
        if s.runs_dir.is_dir():
            for d in sorted(p for p in s.runs_dir.iterdir() if p.is_dir() and p.name not in known):
                rep, meta = load_report(s, d.name), read_meta(d)
                if not (rep or meta):
                    continue
                run = Run(id=d.name, status="done" if rep else "failed", error=None if rep else "no report.json",
                          target_url=(rep or {}).get("target") or meta.get("target", "?"), label=meta.get("label"),
                          probes=json.dumps(meta.get("probes") or sorted((rep or {}).get("probe_versions", {}))),
                          manifest=meta.get("manifest"),
                          created_at=datetime.fromisoformat((rep or {}).get("started_at") or meta["created_at"]),
                          finished_at=datetime.fromisoformat(rep["finished_at"]) if rep and rep.get("finished_at") else None,
                          findings=len((rep or {}).get("findings", [])),
                          requests=sum(1 for t in load_traces(s, d.name) if t.get("final", True)))
                if run.manifest:
                    try:
                        sc = run_score(s, run)
                        run.accuracy, run.points = (sc["accuracy"], sc["points"]) if sc else (None, None)
                    except ValueError:
                        run.manifest = None  # manifest named in meta.json is not in manifests_dir here
                db.add(run)
        db.commit()
