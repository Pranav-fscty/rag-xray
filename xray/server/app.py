"""`xray serve`: JSON API under /api, dashboard pages under /. Run with create_app() (uvicorn factory)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlmodel import Session, col, select

from xray.config import Settings
from xray.findings import Report
from xray.probes.base import discover
from xray.runner import check_probes
from xray.scoring import SCORED, VERDICTS
from xray.server import views
from xray.server.jobs import TERMINAL, Jobs
from xray.server.store import (
    Run,
    engine_for,
    find_trace,
    list_manifests,
    load_report,
    manifest_file,
    run_score,
    sync_from_disk,
)
from xray.trace import new_run_id

HERE = Path(__file__).parent
VERSION = "1.1.0"  # = pyproject version


class RunCreate(BaseModel):
    target_url: str = Field(description="must be in server.allowed_targets (exact match)")
    probes: list[str] = Field(default=[], description="probe names; empty = all")
    preset_label: str | None = Field(default=None, description="free text, e.g. 'baseline' or 'reranker-on'")
    manifest_path: str | None = Field(default=None, description="file name inside server.manifests_dir; enables /score")


class RunOut(BaseModel):
    id: str
    status: str
    target_url: str
    label: str | None
    probes: list[str]
    manifest: str | None
    created_at: datetime
    finished_at: datetime | None
    error: str | None
    findings: int
    requests: int
    accuracy: float | None
    points: float | None

    @classmethod
    def of(cls, r: Run) -> RunOut:
        return cls(**{**r.model_dump(), "probes": json.loads(r.probes)})


class PropertyScore(BaseModel):
    verdict: str
    rule: str
    guess: Any
    truth: Any
    confidence: float | None


class ScoreOut(BaseModel):
    preset: str | None
    properties: dict[str, PropertyScore]
    counts: dict[str, int]
    accuracy: float
    points: float


class TraceOut(BaseModel):
    run_id: str
    trace: dict[str, Any]


def _norm_url(u: str) -> str:
    return u.strip().rstrip("/")


def create_app(settings: Settings | None = None,
               transport_factory: Callable[[], httpx.AsyncBaseTransport] | None = None) -> FastAPI:
    s = settings or Settings()
    eng = engine_for(s)
    jobs = Jobs(s, eng, transport_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        sync_from_disk(s, eng)
        yield

    app = FastAPI(title="RAG X-Ray", version=VERSION, lifespan=lifespan,
                  description="Black-box scans of a RAG app's pipeline. Scans only allowlisted targets.")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    tpl = Jinja2Templates(directory=HERE / "templates")
    tpl.env.globals.update(VERDICTS=VERDICTS, SCORED=SCORED, short=views.short, version=VERSION)
    tpl.env.filters["dt"] = lambda d: d.strftime("%Y-%m-%d %H:%M") if d else "—"
    tpl.env.filters["pct"] = lambda x: "—" if x is None else f"{x * 100:.0f}%"
    app.state.jobs, app.state.settings = jobs, s

    def get_run(run_id: str) -> Run:
        with Session(eng) as db:
            run = db.get(Run, run_id)
        if not run:
            raise HTTPException(404, f"no run {run_id}")
        return run

    def all_runs() -> list[Run]:
        with Session(eng) as db:
            return list(db.exec(select(Run).order_by(col(Run.created_at).desc())))

    def create_run(body: RunCreate) -> Run:
        target = _norm_url(body.target_url)
        if target not in {_norm_url(u) for u in s.server.allowed_targets}:
            raise HTTPException(403, f"target {target} is not in server.allowed_targets")
        try:
            probes = check_probes(body.probes or None)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if body.manifest_path:
            try:
                manifest_file(s, body.manifest_path)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
        if jobs.pending() >= s.server.max_queued_scans:
            raise HTTPException(429, "too many scans queued; try again later")
        run = Run(id=new_run_id(), target_url=target, label=body.preset_label or None, probes=json.dumps(probes),
                  manifest=body.manifest_path or None)
        with Session(eng) as db:
            db.add(run)
            db.commit()
            db.refresh(run)
        jobs.start(run)
        return run

    # ---------------- API ----------------
    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok", "version": VERSION, "running_scans": jobs.pending()}

    @app.post("/api/runs", response_model=RunOut, status_code=202, tags=["runs"])
    async def post_run(body: RunCreate) -> RunOut:
        return RunOut.of(create_run(body))

    @app.get("/api/runs", response_model=list[RunOut], tags=["runs"])
    def list_runs(label: str | None = None, status: str | None = None) -> list[RunOut]:
        return [RunOut.of(r) for r in all_runs() if (label is None or r.label == label)
                and (status is None or r.status == status)]

    @app.get("/api/runs/{run_id}", response_model=RunOut, tags=["runs"])
    def get_run_api(run_id: str) -> RunOut:
        return RunOut.of(get_run(run_id))

    @app.get("/api/runs/{run_id}/findings", response_model=Report, tags=["runs"])
    def findings(run_id: str) -> Report:
        get_run(run_id)
        rep = load_report(s, run_id)
        if rep is None:
            raise HTTPException(409, "run has no report yet")
        return Report.model_validate(rep)

    @app.get("/api/runs/{run_id}/score", response_model=ScoreOut, tags=["runs"])
    def score_api(run_id: str) -> Any:
        run = get_run(run_id)
        if not run.manifest:
            raise HTTPException(404, "run was started without a manifest")
        sc = run_score(s, run)
        if sc is None:
            raise HTTPException(409, "run has no report yet")
        return sc

    @app.get("/api/runs/{run_id}/events", tags=["runs"], response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
    async def events(run_id: str, request: Request) -> StreamingResponse:
        run = get_run(run_id)

        async def gen() -> AsyncIterator[str]:
            if run_id not in jobs.events:  # not started by this server process: one final status event
                yield f"data: {json.dumps({'type': 'status', 'status': run.status})}\n\n"
                return
            seen = 0
            while not await request.is_disconnected():
                evs = jobs.events[run_id][seen:]
                for e in evs:
                    yield f"data: {json.dumps(e)}\n\n"
                seen += len(evs)
                if evs and evs[-1]["type"] == "status" and evs[-1]["status"] in TERMINAL:
                    return
                if not await jobs.wait(run_id, seen):
                    yield ": keep-alive\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/traces/{trace_id}", response_model=TraceOut, tags=["traces"])
    def trace(trace_id: str, run_id: str | None = Query(None, description="speeds up the lookup")) -> TraceOut:
        if run_id:
            get_run(run_id)
        hit = find_trace(s, trace_id, run_id)
        if not hit:
            raise HTTPException(404, f"no trace {trace_id}")
        return TraceOut(run_id=hit[0], trace=hit[1])

    # ---------------- dashboard ----------------
    def page(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        return tpl.TemplateResponse(request, name, {"page": name.split(".")[0], **ctx})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def runs_page(request: Request) -> HTMLResponse:
        return page(request, "runs.html", runs=all_runs())

    @app.get("/ui/runs-table", response_class=HTMLResponse, include_in_schema=False)
    def runs_table(request: Request) -> HTMLResponse:
        return page(request, "_runs_table.html", runs=all_runs())

    @app.get("/scan/new", response_class=HTMLResponse, include_in_schema=False)
    def new_scan(request: Request, error: str | None = None) -> HTMLResponse:
        probes = {n: c for n, c in sorted(discover().items()) if not n.startswith("_")}
        return page(request, "new_scan.html", targets=s.server.allowed_targets, manifests=list_manifests(s),
                    probes=probes, error=error)

    @app.post("/scan/new", include_in_schema=False)
    async def new_scan_post(target_url: str = Form(...), probes: list[str] = Form(default=[]),
                      preset_label: str = Form(""), manifest_path: str = Form("")) -> RedirectResponse:
        try:
            run = create_run(RunCreate(target_url=target_url, probes=probes, preset_label=preset_label or None,
                                       manifest_path=manifest_path or None))
        except HTTPException as e:
            return RedirectResponse(f"/scan/new?error={e.detail}", status_code=303)
        return RedirectResponse(f"/runs/{run.id}", status_code=303)

    @app.get("/runs/{run_id}", response_class=HTMLResponse, include_in_schema=False)
    def run_page(request: Request, run_id: str) -> HTMLResponse:
        return page(request, "run.html", **views.run_view(s, get_run(run_id)))

    @app.get("/runs/{run_id}/chaos", response_class=HTMLResponse, include_in_schema=False)
    def chaos_page(request: Request, run_id: str) -> HTMLResponse:
        return page(request, "chaos.html", **views.run_view(s, get_run(run_id)))

    @app.get("/ui/traces/{trace_id}", response_class=HTMLResponse, include_in_schema=False)
    def trace_partial(request: Request, trace_id: str, run_id: str | None = None) -> HTMLResponse:
        hit = find_trace(s, trace_id, run_id)
        if not hit:
            raise HTTPException(404, f"no trace {trace_id}")
        return page(request, "_trace.html", t=views.trace_view(s, hit[1]))

    @app.get("/scorecard", response_class=HTMLResponse, include_in_schema=False)
    def scorecard(request: Request) -> HTMLResponse:
        latest: dict[str, Run] = {}
        for r in all_runs():  # newest first: keep the latest scored run per label
            if r.status == "done" and r.manifest and (r.label or r.id) not in latest:
                latest[r.label or r.id] = r
        cols: list[dict[str, Any]] = []
        for lab, r in sorted(latest.items()):
            try:
                sc = run_score(s, r)
            except ValueError:
                continue
            if sc:
                cols.append({"label": lab, "run": r, "score": sc})
        tot = {v: sum(c["score"]["counts"][v] for c in cols) for v in VERDICTS}
        n = sum(tot.values())
        return page(request, "scorecard.html", cols=cols, totals=tot,
                    overall=(tot["correct"] / n) if n else None,
                    by_property={p: sum(c["score"]["properties"][p]["verdict"] == "correct" for c in cols) for p in SCORED})

    @app.get("/compare", response_class=HTMLResponse, include_in_schema=False)
    def compare(request: Request, a: str | None = None, b: str | None = None) -> HTMLResponse:
        runs = [r for r in all_runs() if r.status == "done"]
        ctx: dict[str, Any] = {"runs": runs, "a": a, "b": b, "rows": None}
        if a and b:
            va, vb = views.run_view(s, get_run(a)), views.run_view(s, get_run(b))
            ctx.update(va=va, vb=vb, rows=views.compare_view(va, vb))
        return page(request, "compare.html", **ctx)

    return app

