"""Background scans: one asyncio task per run, at most server.max_concurrent_scans at a time. Each scan runs in a
worker thread with its own event loop, so a probe that blocks (e.g. a docker call during fault injection) never
stalls the web server. Progress events are kept in memory for SSE; the files in runs/<id>/ are the record."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
from sqlalchemy import Engine
from sqlmodel import Session

from xray.config import Settings
from xray.runner import run_scan
from xray.server.store import Run, run_score

TERMINAL = ("done", "failed")


class Jobs:
    def __init__(self, s: Settings, eng: Engine,
                 transport_factory: Callable[[], httpx.AsyncBaseTransport] | None = None):
        self.s, self.eng, self.transport_factory = s, eng, transport_factory
        self.events: dict[str, list[dict]] = {}
        self._changed: dict[str, asyncio.Event] = {}
        self._tasks: set[asyncio.Task] = set()
        self._sem: asyncio.Semaphore | None = None

    def pending(self) -> int:
        return len(self._tasks)

    def start(self, run: Run) -> None:
        self._sem = self._sem or asyncio.Semaphore(self.s.server.max_concurrent_scans)
        self.events[run.id] = []
        task = asyncio.create_task(self._run(run.id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def push(self, run_id: str, ev: dict) -> None:
        self.events.setdefault(run_id, []).append({**ev, "t": round(time.time(), 3)})
        if (e := self._changed.pop(run_id, None)) is not None:
            e.set()

    async def wait(self, run_id: str, seen: int, timeout: float = 15.0) -> bool:
        """Wait until there are more than `seen` events; False on timeout (caller sends a keep-alive)."""
        if len(self.events.get(run_id, [])) > seen:
            return True
        ev = self._changed.setdefault(run_id, asyncio.Event())
        try:
            await asyncio.wait_for(ev.wait(), timeout)
            return True
        except TimeoutError:
            return False

    def _update(self, run_id: str, **fields) -> Run:
        with Session(self.eng) as db:
            run = db.get(Run, run_id)
            assert run is not None
            for k, v in fields.items():
                setattr(run, k, v)
            db.add(run)
            db.commit()
            db.refresh(run)
            return run

    async def _run(self, run_id: str) -> None:
        self.push(run_id, {"type": "status", "status": "queued"})
        assert self._sem is not None
        async with self._sem:
            run = self._update(run_id, status="running")
            self.push(run_id, {"type": "status", "status": "running"})
            loop = asyncio.get_running_loop()
            requests = 0

            def on_event(e: dict) -> None:  # called from the scan thread
                nonlocal requests
                requests += e["type"] == "request"
                loop.call_soon_threadsafe(self.push, run_id, e)

            settings = self.s.model_copy(update={"target_url": run.target_url})
            transport = self.transport_factory() if self.transport_factory else None
            try:
                report = await asyncio.to_thread(asyncio.run, run_scan(
                    settings, json.loads(run.probes), run_id=run_id, label=run.label, manifest=run.manifest,
                    # Never read the response cache: its key can't see which build/preset is deployed behind the
                    # same URL, so a cached reply from an earlier scan would leak into this one (it did: 36/98).
                    use_cache=False, on_event=on_event, transport=transport,
                    allow_faults=self.s.server.allow_faults))
                run = self._update(run_id, status="done", findings=len(report.findings), requests=requests,
                                   finished_at=datetime.now(UTC))
                sc = run_score(self.s, run)
                if sc:
                    run = self._update(run_id, accuracy=sc["accuracy"], points=sc["points"])
                self.push(run_id, {"type": "status", "status": "done", "findings": run.findings})
            except Exception as e:  # noqa: BLE001 - any scan failure becomes a failed run, never a dead task
                self._update(run_id, status="failed", error=f"{type(e).__name__}: {e}"[:500], requests=requests,
                             finished_at=datetime.now(UTC))
                self.push(run_id, {"type": "status", "status": "failed", "error": f"{type(e).__name__}: {e}"[:500]})
