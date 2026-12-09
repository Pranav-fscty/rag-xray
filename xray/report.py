"""`xray report <run_id> --html`: one self-contained HTML file (inline CSS, inline SVG, no JS, no server)."""
from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from xray.config import Settings
from xray.scoring import SCORED, VERDICTS
from xray.server import views
from xray.server.store import Run, load_report, load_traces

SERVER = Path(__file__).parent / "server"


def svg_timeline(tl: dict, width: int = 900, height: int = 220) -> str:
    """Latency scatter with fault windows, as inline SVG (colours from the page's CSS variables)."""
    pts, wins = tl["points"], tl["windows"]
    if not pts:
        return ""
    pad_l, pad_b, pad_t, pad_r = 44, 26, 10, 10
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    xmax = max(tl["duration"], 1.0)
    ymax = max(p["y"] for p in pts) * 1.08 or 1.0
    X = lambda x: pad_l + x / xmax * w  # noqa: E731
    Y = lambda y: pad_t + h - y / ymax * h  # noqa: E731
    out = [f'<svg class="svgchart" viewBox="0 0 {width} {height}" role="img" aria-label="Latency over time, fault windows shaded">']
    for wd in wins:
        out.append(f'<rect x="{X(wd["x0"]):.1f}" y="{pad_t}" width="{max(1.0, X(wd["x1"]) - X(wd["x0"])):.1f}" height="{h}" '
                   f'fill="var(--fault)"><title>{html.escape(str(wd.get("action")))} {html.escape(str(wd.get("container")))}</title></rect>')
    digits = 0 if ymax >= 10 else 1 if ymax >= 1 else 2  # sub-second targets need decimals on the axis
    for frac in (0, .5, 1):
        y = ymax * frac
        out.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="var(--line)"/>'
                   f'<text x="{pad_l - 6}" y="{Y(y) + 4:.1f}" font-size="11" text-anchor="end" fill="var(--muted)">{y:.{digits}f}s</text>')
    out.append(f'<text x="{pad_l + w}" y="{height - 6}" font-size="11" text-anchor="end" fill="var(--muted)">{xmax:.0f} s</text>'
               f'<text x="{pad_l}" y="{height - 6}" font-size="11" fill="var(--muted)">0 s</text>')
    for p in pts:
        tip = html.escape(f'{p["probe"]} {p["y"]}s' + (f' fault {p["fault"]}' if p["fault"] else ""))
        if p["ok"]:
            ring = ' stroke="var(--partial)" stroke-width="2"' if p["changed"] else ""
            out.append(f'<circle cx="{X(p["x"]):.1f}" cy="{Y(p["y"]):.1f}" r="{4 if p["changed"] else 2.6}" fill="var(--accent)"{ring}><title>{tip}</title></circle>')
        else:
            x, y = X(p["x"]), Y(p["y"])
            out.append(f'<path d="M{x - 4:.1f},{y - 4:.1f}L{x + 4:.1f},{y + 4:.1f}M{x - 4:.1f},{y + 4:.1f}L{x + 4:.1f},{y - 4:.1f}" '
                       f'stroke="var(--wrong)" stroke-width="2"><title>{tip}</title></path>')
    out.append("</svg>")
    return "".join(out)


def render_html(s: Settings, run_id: str, manifest: str | None = None) -> str:
    rep = load_report(s, run_id)
    if rep is None:
        raise FileNotFoundError(f"{s.runs_dir / run_id / 'report.json'} not found")
    from xray.runner import read_meta
    meta = read_meta(s.runs_dir / run_id)
    traces = load_traces(s, run_id)
    run = Run(id=run_id, status="done", target_url=rep["target"], label=meta.get("label"),
              probes=json.dumps(sorted(rep.get("probe_versions", {}))), manifest=manifest or meta.get("manifest"),
              created_at=datetime.fromisoformat(rep["started_at"]),
              finished_at=datetime.fromisoformat(rep["finished_at"]) if rep.get("finished_at") else None,
              findings=len(rep["findings"]), requests=sum(1 for t in traces if t.get("final", True)))
    v = views.run_view(s, run)
    by_id = {t["trace_id"]: views.trace_view(s, t) for t in traces}
    evidence = {tid: by_id[tid] for f in v["findings"] for tid in f["evidence"][:12] if tid in by_id}
    res = s.runs_dir / run_id / "resilience.json"
    resilience = json.loads(res.read_text(encoding="utf-8")) if res.exists() else None
    env = Environment(loader=FileSystemLoader(SERVER / "templates"), autoescape=select_autoescape())
    env.filters["pct"] = lambda x: "—" if x is None else f"{x * 100:.0f}%"
    env.filters["dt"] = lambda d: d.strftime("%Y-%m-%d %H:%M") if d else "—"
    return env.get_template("report.html").render(
        **v, css=(SERVER / "static" / "app.css").read_text(encoding="utf-8"), svg=svg_timeline(v["timeline"]),
        evidence=evidence, resilience=resilience, SCORED=SCORED, VERDICTS=VERDICTS, short=views.short,
        generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))
