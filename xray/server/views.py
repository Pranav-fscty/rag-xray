"""Data for the pages (and the static HTML report): plain dicts built from a run's files."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from xray.adapters import TargetAdapter
from xray.config import Settings
from xray.findings import Finding, merge_duplicates
from xray.scoring import SCORED
from xray.server.store import Run, load_faults, load_report, load_traces, run_score


def short(v: Any, n: int = 90) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 1] + "…"


def answer_of(s: Settings, trace: dict) -> str | None:
    body = trace.get("response")
    try:
        raw = json.loads(body) if isinstance(body, str) else body
    except ValueError:
        return body
    return TargetAdapter(s.adapter).extract(raw).answer


def trace_view(s: Settings, t: dict) -> dict:
    body = t.get("request", {}).get("body")
    q = body.get(s.adapter.question_field) if isinstance(body, dict) else None
    try:
        parsed = json.loads(t["response"]) if isinstance(t.get("response"), str) else t.get("response")
    except ValueError:
        parsed = t.get("response")
    return {"trace_id": t["trace_id"], "probe": t.get("probe"), "status": t.get("status"),
            "latency_s": t.get("latency_s"), "question": q, "answer": answer_of(s, t), "fault_id": t.get("fault_id"),
            "error": t.get("error"), "cache_hit": t.get("cache_hit"), "ts": t.get("ts"),
            "raw": json.dumps({**t, "response": parsed}, indent=2, ensure_ascii=False)}


def findings_view(report: dict, sc: dict | None) -> list[dict]:
    scored = sc["properties"] if sc else {}
    best: dict[str, int] = {}
    # reports written before v1.1 can hold two findings for one property: show the scored one, the rest as support
    fs = [f.model_dump() for f in merge_duplicates([Finding(**f) for f in report.get("findings", [])])]
    for i, f in enumerate(fs):
        if f["property"] not in best or f["confidence"] > fs[best[f["property"]]]["confidence"]:
            best[f["property"]] = i
    out = []
    for i, f in enumerate(fs):
        row = scored.get(f["property"]) if best.get(f["property"]) == i else None
        out.append({**f, "value_json": json.dumps(f["value"], indent=2, ensure_ascii=False),
                    "value_short": short(f["value"]) + (f"  · reason: {f['reason']}" if f.get("reason") else ""),
                    "verdict": row["verdict"] if row else None, "rule": row["rule"] if row else None,
                    "truth": short(row["truth"]) if row else None,
                    "scored": f["property"] in SCORED, "confirmations": f.get("confirmations") or [],
                    "supporting": [{**x, "value_short": short(x["value"])} for x in f.get("supporting") or []]})
    order = {p: i for i, p in enumerate(SCORED)}
    return sorted(out, key=lambda f: (order.get(f["property"], 99), -f["confidence"]))


def _ts(t: dict) -> float:
    return datetime.fromisoformat(t["ts"]).timestamp()


def timeline(s: Settings, traces: list[dict], faults: list[dict]) -> dict:
    """Requests on a time axis (start = written-at minus latency) and fault windows, in seconds since the first
    request. `changed` = during a fault the same request got a different answer/status than outside any fault."""
    fin = [t for t in traces if t.get("final", True) and not t.get("cache_hit") and t.get("latency_s") is not None]
    if not fin:
        return {"points": [], "windows": [], "duration": 0}
    normal: dict[str, tuple] = {}
    for t in fin:
        if not t.get("fault_id"):
            normal.setdefault(t["request_key"], (t["status"], (answer_of(s, t) or "").strip().lower()))
    t0 = min(_ts(t) - t["latency_s"] for t in fin)
    pts = []
    for t in fin:
        ref = normal.get(t["request_key"])
        changed = bool(t.get("fault_id") and ref and ref != (t["status"], (answer_of(s, t) or "").strip().lower()))
        pts.append({"x": round(_ts(t) - t["latency_s"] - t0, 2), "y": round(t["latency_s"], 3), "trace": t["trace_id"],
                    "probe": t.get("probe"), "ok": 200 <= t["status"] < 300, "fault": t.get("fault_id"),
                    "changed": changed})
    wins = []
    for f in faults:
        a = datetime.fromisoformat(f["started_at"]).timestamp() - t0
        b = datetime.fromisoformat(f["ended_at"]).timestamp() - t0 if f.get("ended_at") else max(p["x"] for p in pts)
        wins.append({**f, "x0": round(a, 2), "x1": round(b, 2)})
    return {"points": pts, "windows": wins, "duration": max([p["x"] + p["y"] for p in pts] + [w["x1"] for w in wins])}


def fault_effects(report: dict, faults: list[dict], tl: dict) -> list[dict]:
    """Per fault: its window, requests during it, how many failed/changed, and the guesses it confirmed/ruled out."""
    out = []
    for w in tl["windows"] or [{**f, "x0": None, "x1": None} for f in faults]:
        fid = w["fault_id"]
        inside = [p for p in tl["points"] if p["fault"] == fid]
        conf = [{"property": f["property"], "value": short(g["value"], 60), **c}
                for f in report.get("findings", []) for g in [f, *(f.get("supporting") or [])]
                for c in (g.get("confirmations") or []) if c.get("fault_id") == fid]
        out.append({**w, "requests": len(inside), "failed": sum(not p["ok"] for p in inside),
                    "changed": sum(p["changed"] for p in inside), "confirmations": conf})
    return out


def run_view(s: Settings, run: Run) -> dict:
    report = load_report(s, run.id)
    sc = None
    if report and run.manifest:
        try:
            sc = run_score(s, run)
        except ValueError:
            sc = None
    faults = load_faults(s, run.id)
    tl = timeline(s, load_traces(s, run.id), faults) if report else {"points": [], "windows": [], "duration": 0}
    return {"run": run, "probes": json.loads(run.probes), "report": report, "score": sc,
            "findings": findings_view(report, sc) if report else [], "timeline": tl,
            "faults": fault_effects(report, faults, tl) if report else []}


def compare_view(a: dict, b: dict) -> list[dict]:
    """Per property: the most confident value in each run and whether it changed."""
    def best(v: dict) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for f in v["findings"]:
            if f["property"] not in out:  # findings_view is sorted by confidence within a property
                out[f["property"]] = f
        return out
    ba, bb = best(a), best(b)
    props = list(dict.fromkeys([*SCORED, *ba, *bb]))
    rows = []
    for p in props:
        fa, fb = ba.get(p), bb.get(p)
        va, vb = (fa or {}).get("value"), (fb or {}).get("value")
        rows.append({"property": p, "a": fa, "b": fb, "changed": json.dumps(va, sort_keys=True) != json.dumps(vb, sort_keys=True)})
    return rows
