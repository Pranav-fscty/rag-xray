"""xray CLI: scan | chaos | replay | report | score | show | ping | probe | serve."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer

from xray.client import XrayClient
from xray.config import Settings
from xray.findings import Report
from xray.runner import check_probes, run_scan

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _run_dir(run: str, s: Settings | None = None) -> Path:
    """A run directory, or a run id under runs_dir."""
    p = Path(run)
    if (p / "report.json").exists() or (p / "traces.jsonl").exists():
        return p
    q = (s or Settings()).runs_dir / run
    if q.exists():
        return q
    raise typer.BadParameter(f"{run!r} is neither a run directory nor a run id under {(s or Settings()).runs_dir}")


@app.command()
def scan(target: Path = typer.Option(..., exists=True, dir_okay=False, help="target config YAML (see targets/)"),
         allow_faults: bool = typer.Option(False, "--allow-faults",
                                           help="let the chaos probe pause/stop/restart the containers named in the "
                                                "config (also needs faults.enabled: true there)"),
         i_own_this_target: bool = typer.Option(False, "--i-own-this-target",
                                                help="scan a host that isn't localhost / private-network"),
         out: Path = typer.Option(Path("runs"), help="directory for runs/<run_id>/"),
         only: Optional[list[str]] = typer.Option(None, help="probe name; repeatable"),
         label: Optional[str] = typer.Option(None, help="preset label, e.g. default"),
         manifest: Optional[str] = typer.Option(None, help="manifest name, recorded for scoring later (never read "
                                                          "by probes)")):
    """Scan the RAG service described by a target YAML; write <out>/<run_id>/."""
    cfg, s = _load_gated(target, i_own_this_target)
    if cfg.faults.enabled and not allow_faults:
        typer.echo("faults are enabled in the config but --allow-faults was not given: the chaos probe will skip.")
    if allow_faults and not cfg.faults.enabled:
        typer.echo("--allow-faults given, but faults.enabled is false in the config: no faults.")
    s = s.model_copy(update={"runs_dir": out})
    try:
        names = check_probes(only)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    def on_event(e: dict) -> None:
        if e["type"] == "probe_start":
            typer.echo(f"running {e['probe']} ...")
        elif e["type"] == "budget":
            typer.echo(f"scan budget reached: {e['detail']}", err=True)
        elif e["type"] == "resilience_error":
            typer.echo(f"resilience analysis failed: {e['detail']}", err=True)

    report = asyncio.run(run_scan(s, names, use_cache=cfg.cache == "read", label=label, manifest=manifest,
                                  on_event=on_event, allow_faults=allow_faults,
                                  target_yaml=target.read_text(encoding="utf-8"), target_dir=target.parent))
    typer.echo(f"wrote {out / report.run_id / 'report.json'}")
    _print(report)
    _print_resilience(out / report.run_id)


def _load_gated(target: Path, i_own_this_target: bool):
    """The target config, refused (exit 2) unless it's localhost / private network or the operator says they own it."""
    from xray.target import is_private, load_target
    try:
        cfg, s = load_target(target)
    except Exception as e:  # noqa: BLE001 - a bad config is a usage error, shown without a traceback
        raise typer.BadParameter(f"{target}: {e}") from e
    if not is_private(cfg.base_url) and not i_own_this_target:
        typer.echo(f"refusing {cfg.base_url}: not localhost or a private network. Scan only what you own or may "
                   "test; if you do, pass --i-own-this-target.", err=True)
        raise typer.Exit(2)
    return cfg, s


@app.command()
def chaos(target: Path = typer.Option(..., exists=True, dir_okay=False, help="target config YAML (see targets/)"),
          allow_faults: bool = typer.Option(False, "--allow-faults",
                                            help="required: let X-Ray pause/stop/restart the containers named in the "
                                                 "config (faults.enabled: true there too)"),
          i_own_this_target: bool = typer.Option(False, "--i-own-this-target",
                                                 help="target a host that isn't localhost / private-network"),
          out: Path = typer.Option(Path("runs"), help="directory for runs/<run_id>/"),
          label: Optional[str] = typer.Option(None, help="preset label, e.g. default")):
    """Run only the fault experiments; write <out>/<run_id>/resilience.json and report.html."""
    cfg, s = _load_gated(target, i_own_this_target)
    if not allow_faults or not cfg.faults.enabled:
        typer.echo("xray chaos breaks containers on purpose, so it needs both --allow-faults and faults.enabled: "
                   "true (with faults.container_prefix) in the target config.", err=True)
        raise typer.Exit(2)
    s = s.model_copy(update={"runs_dir": out})
    typer.echo(f"chaos on {cfg.base_url}: only containers starting with {cfg.faults.container_prefix!r} are touched, "
               "and every fault is undone when its window ends.")
    def on_event(e: dict) -> None:
        if e["type"] == "resilience_error":
            typer.echo(f"resilience analysis failed: {e['detail']}", err=True)

    report = asyncio.run(run_scan(s, ["chaos"], use_cache=False, label=label, allow_faults=True, on_event=on_event,
                                  target_yaml=target.read_text(encoding="utf-8"), target_dir=target.parent))
    d = out / report.run_id
    res = d / "resilience.json"
    if not res.exists() or not any(o["fault_id"] for o in json.loads(res.read_text(encoding="utf-8"))["observations"]):
        typer.echo("no fault window produced a finding: the target failed its reference question, no container "
                   "matched, or the analysis failed (see above).", err=True)
        raise typer.Exit(1)
    from xray.report import render_html
    (d / "report.html").write_text(render_html(s, report.run_id), encoding="utf-8")
    typer.echo(f"wrote {d / 'resilience.json'} and {d / 'report.html'}")
    _print_resilience(d)


def _print_resilience(run_dir: Path) -> None:
    p = run_dir / "resilience.json"
    if not p.exists():
        return
    typer.echo("\nresilience (observed on this app, in this run):")
    for f in json.loads(p.read_text(encoding="utf-8"))["findings"]:
        typer.echo(f"  [{f['severity']}] {f['title']}: {f['verdict']}\n      {f['observation']}")


@app.command()
def replay(run_dir: str = typer.Argument(..., help="run directory (or run id) whose traces to replay"),
           out: Path = typer.Option(Path("runs"), help="directory for the new run"),
           only: Optional[list[str]] = typer.Option(None, help="probe name; repeatable (default: the run's probes)")):
    """Re-run the probes on a run's recorded responses (no network). Uses the run's target.yaml if it has one."""
    from xray.target import load_target
    src = _run_dir(run_dir)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8")) if (src / "meta.json").exists() else {}
    base = Path(meta["target_dir"]) if meta.get("target_dir") else src
    s = load_target(src / "target.yaml", base)[1] if (src / "target.yaml").exists() else Settings()
    s = s.model_copy(update={"runs_dir": out})
    names = check_probes(only or meta.get("probes"))
    from xray.trace import TraceStore
    report = asyncio.run(run_scan(s, names, replay=src.name, recorded=TraceStore.load(src)))
    typer.echo(f"wrote {out / report.run_id / 'report.json'}")
    _print(report)


@app.command()
def ping(question: str = typer.Option("What kind of questions can you answer?", help="question to send")):
    """Check the target and print one raw response, to confirm the adapter mapping."""
    s = Settings()

    async def go():
        async with XrayClient(s, use_cache=False) as c:
            if s.adapter.health_path:
                h = await c.request("GET", s.adapter.health_path, probe="ping")
                typer.echo(f"GET {s.adapter.health_path}: status={h.status} error={h.error} body={str(h.raw)[:300]}")
            r = await c.ask(question, probe="ping")
        typer.echo(f"{s.adapter.ask_method} {s.adapter.ask_path}: status={r.status} latency={r.latency_s:.2f}s "
                   f"ttfb={r.ttfb_s if r.ttfb_s is None else round(r.ttfb_s, 2)}s streamed={r.streamed} "
                   f"chunks={len(r.chunk_times_s or [])} error={r.error}")
        typer.echo("raw response:")
        typer.echo(json.dumps(r.raw, indent=2, ensure_ascii=False) if not isinstance(r.raw, str) else r.raw)
        e = r.extracted
        typer.echo(f"\nanswer_path={e.answer_path!r} citations_path={e.citations_path!r}"
                   f"{'  (auto-detected: pin them in xray.toml)' if not s.adapter.answer_path else ''}")
        typer.echo(f"answer: {(e.answer or '')[:300]!r}")
        typer.echo(f"citations: {e.citations!r}")
        if not r.ok or e.answer is None:
            raise typer.Exit(1)

    asyncio.run(go())


@app.command()
def probe(only: Optional[list[str]] = typer.Option(None, help="probe name; repeatable"),
          no_cache: bool = typer.Option(False, "--no-cache", help="never read the response cache"),
          replay: Optional[str] = typer.Option(None, help="run_id: re-run probes on that run's recorded responses"),
          label: Optional[str] = typer.Option(None, help="preset label shown in the dashboard, e.g. baseline"),
          manifest: Optional[str] = typer.Option(None, help="manifest file name in server.manifests_dir, for scoring "
                                                            "after the scan (probes never read it)"),
          allow_faults: bool = typer.Option(False, "--allow-faults", help="needed with [faults] enabled = true")):
    """Legacy: run probes with xray.toml settings (prefer `xray scan --target`). Writes runs/<run_id>/."""
    s = Settings()
    try:
        names = check_probes(only)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    def on_event(e: dict) -> None:
        if e["type"] == "probe_start":
            typer.echo(f"running {e['probe']} ...")

    report = asyncio.run(run_scan(s, names, use_cache=not no_cache, replay=replay, label=label, manifest=manifest,
                                  on_event=on_event, allow_faults=allow_faults))
    typer.echo(f"wrote {s.runs_dir / report.run_id / 'report.json'}")
    _print(report)


@app.command()
def score(run_dir: str = typer.Argument(..., help="run directory (or run id)"),
          manifest: str = typer.Option(..., help="path to a ground-truth manifest JSON")):
    """Score a finished run against a manifest (Phase C). Rules: xray/scoring/README.md."""
    from xray.scoring import score as do_score
    rep = json.loads((_run_dir(run_dir) / "report.json").read_text(encoding="utf-8"))
    sc = do_score(rep, json.loads(Path(manifest).read_text(encoding="utf-8")))
    for prop, r in sc["properties"].items():
        typer.echo(f"{prop:24} {r['verdict']:9} guess={json.dumps(r['guess'], ensure_ascii=False)[:60]}  "
                   f"truth={json.dumps(r['truth'], ensure_ascii=False)[:60]}")
    typer.echo(f"\naccuracy {sc['accuracy']:.0%}  points {sc['points']:.0%}  counts {sc['counts']}")


@app.command()
def report(run_dir: str = typer.Argument(..., help="run directory (or run id)"),
           html: bool = typer.Option(True, "--html/--no-html", help="self-contained HTML (the only format)"),
           out: Optional[Path] = typer.Option(None, help="output file (default runs/<run_id>/report.html)"),
           manifest: Optional[str] = typer.Option(None, help="manifest name in server.manifests_dir to score with")):
    """Write a single static HTML report (scorecard + findings + evidence) that opens without the server."""
    from xray.report import render_html
    d = _run_dir(run_dir)
    s = Settings().model_copy(update={"runs_dir": d.parent})
    dest = out or d / "report.html"
    dest.write_text(render_html(s, d.name, manifest), encoding="utf-8")
    typer.echo(f"wrote {dest}")


@app.command()
def serve(host: Optional[str] = typer.Option(None, help="default server.host (127.0.0.1)"),
          port: Optional[int] = typer.Option(None, help="default server.port (8765)")):
    """Start the API + dashboard. Scans only targets in server.allowed_targets."""
    import uvicorn

    from xray.server.app import create_app
    s = Settings()
    uvicorn.run(create_app(s), host=host or s.server.host, port=port or s.server.port, log_level="info")


@app.command()
def show(run_dir: str = typer.Argument(..., help="run directory (or run id)")):
    """Readable summary of a run's findings."""
    _print(Report.model_validate_json((_run_dir(run_dir) / "report.json").read_text(encoding="utf-8")))


def _print(rep: Report) -> None:
    typer.echo(f"\nrun {rep.run_id}  target {rep.target}" + (f"  (replay of {rep.replay_of})" if rep.replay_of else ""))
    for f in rep.findings:
        typer.echo(f"\n[{f.property}] confidence {f.confidence:.2f} (uncalibrated)  evidence {len(f.evidence)} traces  ({f.method})")
        typer.echo("  " + json.dumps(f.value, ensure_ascii=False) + (f"   reason: {f.reason}" if f.reason else ""))
        if f.notes:
            typer.echo(f"  notes: {f.notes}")


if __name__ == "__main__":
    app()
