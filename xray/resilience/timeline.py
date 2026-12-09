"""A run's fault windows and requests on one clock, read from runs/<id>/faults.jsonl and traces.jsonl. No verdicts
here: this is the shared data layer of the resilience analysis and of scripts/chaos_inventory.py."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from xray.config import Settings, load_profile
from xray.probes.chaos import role_of


def _t(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def _get(body, dotted: str):
    for k in dotted.split("."):
        if not isinstance(body, dict):
            return None
        body = body.get(k)
    return body


def error_type(error: str | None) -> str | None:
    """'transport: RemoteProtocolError: Server disconnected ...' -> 'transport/RemoteProtocolError'."""
    if not error:
        return None
    m = re.match(r"(\w+): (\w+)", error)
    return f"{m.group(1)}/{m.group(2)}" if m else error.split(":")[0][:40]


@dataclass
class Req:
    trace_id: str
    probe: str
    kind: str              # "ask" | "health" | "other"
    status: int            # 0 = no HTTP response (transport error or client timeout)
    latency_s: float
    start: float           # epoch seconds; traces record the end time, start = end - latency
    end: float
    error: str | None
    fault_id: str | None   # the fault active when the request was sent
    question: str | None = None
    ood: bool = False      # an out-of-corpus question of the target's question profile
    invalid_body: bool = False  # deliberately malformed request (the chaos probe's 422 overhead check)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def failed(self) -> bool:
        """A server-side failure: 5xx or no HTTP response at all. 4xx is the client's fault and doesn't count."""
        return self.status == 0 or self.status >= 500

    @property
    def error_type(self) -> str | None:
        return error_type(self.error)


@dataclass
class Window:
    fault_id: str
    action: str            # pause | stop | restart
    container: str
    role: str              # api | llm | vector | other
    start: float
    end: float
    observed: dict = field(default_factory=dict)
    restore_error: str | None = None
    parent: str | None = None  # the fault this one was injected under (e.g. a pause inside a stop)

    @property
    def duration_s(self) -> float:
        return self.end - self.start


@dataclass
class Timeline:
    windows: list[Window]
    requests: list[Req]      # final attempts only, sorted by start

    def inside(self, w: Window, kind: str | None = None) -> list[Req]:
        return [r for r in self.requests if r.fault_id == w.fault_id and (kind is None or r.kind == kind)]

    def after(self, t: float, kind: str | None = None) -> list[Req]:
        return [r for r in self.requests if r.start >= t and (kind is None or r.kind == kind)]

    def outside_faults(self, kind: str | None = None) -> list[Req]:
        return [r for r in self.requests if r.fault_id is None and (kind is None or r.kind == kind)]

    def window(self, fault_id: str | None) -> Window | None:
        return next((w for w in self.windows if w.fault_id == fault_id), None)


def build(faults: list[dict], traces: list[dict], s: Settings) -> Timeline:
    role = role_of(s.faults.roles)
    try:
        ood = tuple(q for g, qs in load_profile(s.question_profile).items() if g.startswith("ood") for q in qs)
    except (OSError, ValueError):
        ood = ()
    ask_path, health_path = s.adapter.ask_path, s.adapter.health_path
    reqs = []
    for t in traces:
        if not t.get("final", True):
            continue
        method, path = t["request"]["method"].upper(), urlsplit(t["request"]["url"]).path
        kind = ("health" if health_path and path == health_path and method == "GET" else
                "ask" if path == ask_path and method == s.adapter.ask_method.upper() else "other")
        q = _get(t["request"].get("body"), s.adapter.question_field) if kind == "ask" else None
        end, lat = _t(t["ts"]), float(t.get("latency_s") or 0.0)
        reqs.append(Req(trace_id=t["trace_id"], probe=t.get("probe", ""), kind=kind, status=int(t.get("status") or 0),
                        latency_s=lat, start=end - lat, end=end, error=t.get("error"), fault_id=t.get("fault_id"),
                        question=q if isinstance(q, str) else None,
                        ood=isinstance(q, str) and q.startswith(ood) if ood else False,
                        invalid_body=kind == "ask" and not isinstance(q, str)))
    reqs.sort(key=lambda r: r.start)
    ws = [Window(fault_id=w["fault_id"], action=w["action"], container=w["container"], role=role(w["container"]),
                 start=_t(w["started_at"]), end=_t(w["ended_at"]), observed=w.get("observed") or {},
                 restore_error=w.get("restore_error")) for w in faults if w.get("ended_at")]
    ws.sort(key=lambda w: w.start)
    for w in ws:  # nested: started inside another window (the injector restores inner faults first)
        outer = [o for o in ws if o is not w and o.start < w.start and w.end <= o.end]
        w.parent = (w.observed or {}).get("under") or (outer[-1].fault_id if outer else None)
    return Timeline(ws, reqs)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def load(faults_path: Path, traces_path: Path, s: Settings) -> Timeline:
    return build(_jsonl(Path(faults_path)), _jsonl(Path(traces_path)), s)
