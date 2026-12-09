"""Async client: concurrency cap, requests/sec limit, retries with backoff, SQLite response cache, tracing, replay."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from xray.adapters import Extracted, TargetAdapter, stream_events
from xray.config import Settings
from xray.probes.base import REGISTRY
from xray.trace import TraceStore

STREAM_TYPES = ("text/event-stream", "application/x-ndjson", "application/jsonl")


class ReplayMiss(KeyError):
    """The replayed run has no (more) recorded response for this request."""


@dataclass
class Response:
    trace_id: str
    status: int              # 0 = no HTTP response (timeout or connection error)
    raw: Any                 # parsed JSON, or the body text if it isn't JSON
    latency_s: float | None  # on a cache hit: the latency measured when the entry was stored
    ttfb_s: float | None     # time to first body byte; = time to first token only if the target streams
    streamed: bool
    cache_hit: bool
    attempts: int            # 0 for cache hits; every attempt has its own trace line
    error: str | None
    extracted: Extracted
    chunk_times_s: list[float] | None = None  # arrival time of each body chunk since request start; None on cache hit

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def answer(self) -> str | None:
        return self.extracted.answer

    @property
    def citations(self) -> list | None:
        return self.extracted.citations


class RateLimiter:
    """Spaces request starts at least 1/rps apart."""

    def __init__(self, rps: float):
        self.interval = 1 / rps if rps > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        # loop: on Windows asyncio.sleep can return a timer tick (~15 ms) early
        while (delay := start - time.monotonic()) > 0:
            await asyncio.sleep(delay)


class Cache:
    COLS = ("status", "body", "content_type", "latency_s", "ttfb_s")

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, status INT, body TEXT,"
                        " content_type TEXT, latency_s REAL, ttfb_s REAL, created REAL)")

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT " + ",".join(self.COLS) + " FROM responses WHERE key=?", (key,)).fetchone()
        return dict(zip(self.COLS, row)) if row else None

    def put(self, key: str, res: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?)",
                        (key, *(res[c] for c in self.COLS), time.time()))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


class XrayClient:
    def __init__(self, settings: Settings, traces: TraceStore | None = None, *, use_cache: bool = True,
                 transport: httpx.AsyncBaseTransport | None = None, replay: list[dict] | None = None):
        self.s = settings
        self.adapter = TargetAdapter(settings.adapter)
        self.traces = traces
        self.use_cache = use_cache   # False = --no-cache: never read the cache (fresh results are still written)
        self.cache = Cache(settings.cache_path) if replay is None else None
        self.replay: dict[str, deque] | None = None
        self.nonce = uuid.uuid4().hex[:8]  # per-run token for questions that must be new to the target
        if replay is not None:
            self.replay = defaultdict(deque)
            for rec in replay:
                if rec.get("final", True):
                    self.replay[rec["request_key"]].append(rec)
            self.nonce = next((r["nonce"] for r in replay if r.get("nonce")), self.nonce)
        self.limiter = RateLimiter(settings.rps)
        self.sem = asyncio.Semaphore(settings.concurrency)
        self.http = httpx.AsyncClient(base_url=settings.target_url, timeout=settings.timeout_s, transport=transport)
        self.fault_id: str | None = None  # set by xray.faults while a fault is active; copied into each trace
        self.findings: list = []          # findings of probes already run in this scan (the chaos probe reads them)
        self.sent = 0                     # attempts sent in this scan (max_requests)
        self.failing_5xx = False          # a request ended in 5xx on every attempt and nothing has succeeded since
        self.t_start = time.monotonic()   # max_scan_s

    async def __aenter__(self) -> XrayClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.http.aclose()
        if self.cache:
            self.cache.close()

    def request_key(self, method: str, path: str, body: Any) -> str:
        blob = json.dumps([self.s.target_url, self.adapter.fingerprint(), method, path, body], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    async def ask(self, question: str, *, probe: str, use_cache: bool = True, timeout: float | None = None) -> Response:
        method, path, body = self.adapter.build_request(question)
        return await self.request(method, path, body, probe=probe, use_cache=use_cache, timeout=timeout)

    def policy(self, probe: str) -> tuple[int, bool]:
        """(max retries, may read cache) for a probe, from its class: `max_retries` (None = settings; fault probes
        set 0) and properties_targeted (a latency probe never reads the cache, so cached timings never reach it)."""
        cls = REGISTRY.get(probe)
        retries = getattr(cls, "max_retries", None)
        cacheable = cls is None or "latency_profile" not in cls.properties_targeted
        return (self.s.max_retries if retries is None else retries), cacheable

    async def request(self, method: str, path: str, body: Any = None, *, probe: str, use_cache: bool = True,
                      timeout: float | None = None) -> Response:
        """`timeout` overrides settings.timeout_s for this request only."""
        key = self.request_key(method, path, body)
        fault_id = self.fault_id  # the fault active when the request was sent (or, failing that, when it finished)
        retries, cacheable = self.policy(probe)
        if self.replay is not None:
            if not self.replay.get(key):
                raise ReplayMiss(f"no recorded response for {method} {path} {body!r}")
            rec = self.replay[key].popleft()
            tries = [{"status": rec["status"], "body": rec["response"], "content_type": rec["content_type"],
                      "latency_s": rec["latency_s"], "ttfb_s": rec["ttfb_s"], "chunk_times_s": rec.get("chunk_times_s"),
                      "error": rec["error"]}]
            attempts, cache_hit = rec["attempts"], rec["cache_hit"]
        elif use_cache and self.use_cache and cacheable and (hit := self.cache.get(key)):
            tries, attempts, cache_hit = [{**hit, "chunk_times_s": None, "error": None}], 0, True
        else:
            tries, cache_hit = await self._send(method, path, body, retries, timeout), False
            attempts = len(tries)
            if 200 <= tries[-1]["status"] < 300:
                self.cache.put(key, tries[-1])

        res = tries[-1]
        ctype = res["content_type"] or ""
        streamed = any(t in ctype for t in STREAM_TYPES)
        if streamed:
            raw = stream_events(res["body"], ctype)
            extracted = self.adapter.extract_stream(raw)
        else:
            raw = _parse(res["body"])
            extracted = self.adapter.extract(raw)
        ids = [uuid.uuid4().hex[:12] for _ in tries]
        resp = Response(trace_id=ids[-1], status=res["status"], raw=raw, latency_s=res["latency_s"],
                        ttfb_s=res["ttfb_s"], streamed=streamed, cache_hit=cache_hit, attempts=attempts,
                        error=res["error"], extracted=extracted, chunk_times_s=res["chunk_times_s"])
        if self.traces:  # one line per attempt; only the final one (final=true) is evidence and is replayed
            for i, (tid, t) in enumerate(zip(ids, tries), 1):
                self.traces.write({
                    "trace_id": tid, "probe": probe, "ts": datetime.now(timezone.utc).isoformat(),
                    "request": {"method": method, "url": self.s.target_url + path, "body": body}, "request_key": key,
                    "status": t["status"], "response": t["body"], "content_type": t["content_type"],
                    "latency_s": t["latency_s"], "ttfb_s": t["ttfb_s"], "chunk_times_s": t["chunk_times_s"],
                    "streamed": streamed, "cache_hit": cache_hit, "attempt": i if attempts else 0,
                    "attempts": attempts, "final": i == len(tries), "error": t["error"],
                    "replayed": self.replay is not None, "nonce": self.nonce,
                    "fault_id": fault_id or self.fault_id,
                })
        return resp

    def over_budget(self) -> str | None:
        """Scan budget (target safety): a request past max_requests or max_scan_s is not sent."""
        if self.sent >= self.s.max_requests:
            return f"max_requests {self.s.max_requests} reached"
        if time.monotonic() - self.t_start > self.s.max_scan_s:
            return f"max_scan_s {self.s.max_scan_s:g} reached"
        return None

    async def _send(self, method: str, path: str, body: Any, retries: int, timeout: float | None = None) -> list[dict]:
        """All attempts, last one = the result. Retries on 5xx and timeouts only, with exponential backoff."""
        tries = []
        async with self.sem:
            for attempt in range(1, retries + 2):
                if (over := self.over_budget()) is not None:
                    tries.append({"status": 0, "body": "", "content_type": "", "latency_s": None, "ttfb_s": None,
                                  "chunk_times_s": [], "error": f"budget: {over}"})
                    return tries
                await self.limiter.wait()
                self.sent += 1
                t0 = time.perf_counter()
                chunks: list[float] = []
                status, text, ctype, err = 0, "", "", None
                limit = self.s.timeout_s if timeout is None else timeout

                async def fetch(limit: float = limit, chunks: list[float] = chunks, t0: float = t0) -> tuple[int, str, str]:
                    async with self.http.stream(method, path, json=body, timeout=limit) as r:
                        buf = bytearray()
                        async for chunk in r.aiter_bytes():
                            chunks.append(round(time.perf_counter() - t0, 4))
                            buf += chunk
                        return r.status_code, r.headers.get("content-type", ""), buf.decode(r.encoding or "utf-8", errors="replace")
                try:
                    # httpx's timeout bounds each socket operation, not the whole request: a live run saw one request
                    # take 10,370 s with timeout_s = 180. wait_for enforces the total.
                    status, ctype, text = await asyncio.wait_for(fetch(), limit)
                    retry = status >= 500
                except (TimeoutError, httpx.TimeoutException) as e:
                    err, retry = f"timeout: {type(e).__name__}", True
                except httpx.TransportError as e:  # connection refused etc.: not retried, reported as status 0
                    err, retry = f"transport: {type(e).__name__}: {e}", False
                tries.append({"status": status, "body": text, "content_type": ctype,
                              "latency_s": time.perf_counter() - t0, "ttfb_s": chunks[0] if chunks else None,
                              "chunk_times_s": chunks, "error": err})
                if 200 <= status < 300:
                    self.failing_5xx = False
                # a persistent 5xx (one request already failed on every attempt) isn't retried again (DECISIONS 57)
                if not retry or attempt > retries or (status >= 500 and self.failing_5xx):
                    if status >= 500 and retries and attempt > retries:
                        self.failing_5xx = True  # a full retry cycle failed (a fault probe's 0-retry 5xx doesn't count)
                    return tries
                await asyncio.sleep(self.s.backoff_base_s * 2 ** (attempt - 1))
        raise AssertionError("unreachable")
