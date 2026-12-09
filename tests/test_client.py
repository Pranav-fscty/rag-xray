import asyncio
import json
import time

import httpx

from xray.client import XrayClient
from xray.config import AdapterConfig
from xray.trace import TraceStore


def transport(statuses, calls):
    """Replies with the next status in `statuses` (an Exception instance is raised instead); records each call."""
    it = iter(statuses)

    def handler(req: httpx.Request):
        calls.append(time.monotonic())
        s = next(it)
        if isinstance(s, Exception):
            raise s
        return httpx.Response(s, json={"answer": f"a{len(calls)}", "citations": []})
    return httpx.MockTransport(handler)


async def _ask_many(c, n, **kw):
    return await asyncio.gather(*(c.ask(f"q{i}", probe="t", **kw) for i in range(n)))


def test_rate_limit_honored(settings):
    calls = []

    async def go():
        async with XrayClient(settings(rps=10), transport=transport([200] * 5, calls)) as c:
            await _ask_many(c, 5)
    asyncio.run(go())
    assert calls[-1] - calls[0] >= 0.4 * 0.95  # 5 starts at 10/s -> 4 gaps of 0.1 s


def test_retries_5xx_with_backoff(settings):
    calls = []

    async def go():
        async with XrayClient(settings(backoff_base_s=0.05), transport=transport([503, 502, 200], calls)) as c:
            return await c.ask("q", probe="t")
    r = asyncio.run(go())
    assert (r.status, r.attempts) == (200, 3)
    assert calls[1] - calls[0] >= 0.05 * 0.9 and calls[2] - calls[1] >= 0.10 * 0.9  # exponential


def test_retries_timeouts_then_gives_up(settings):
    calls = []
    t = transport([httpx.ReadTimeout("slow")] * 3, calls)

    async def go():
        async with XrayClient(settings(max_retries=2), transport=t) as c:
            return await c.ask("q", probe="t")
    r = asyncio.run(go())
    assert (r.status, r.attempts, len(calls)) == (0, 3, 3) and r.error.startswith("timeout")


def test_no_retry_on_4xx(settings):
    calls = []

    async def go():
        async with XrayClient(settings(), transport=transport([404, 200], calls)) as c:
            return await c.ask("q", probe="t")
    r = asyncio.run(go())
    assert (r.status, r.attempts, len(calls)) == (404, 1, 1)


def test_cache_hit_miss_and_bypass(settings, tmp_path):
    calls = []
    s = settings()
    traces = TraceStore(tmp_path / "run")

    async def go():
        async with XrayClient(s, traces, transport=transport([200, 200, 500, 500, 500], calls)) as c:
            a = await c.ask("q", probe="t")
            b = await c.ask("q", probe="t")
            d = await c.ask("q", probe="t", use_cache=False)
            return a, b, d
    a, b, d = asyncio.run(go())
    assert (a.cache_hit, b.cache_hit, d.cache_hit) == (False, True, False)
    assert b.answer == a.answer and len(calls) == 2
    recs = TraceStore.load(tmp_path / "run")
    assert [r["cache_hit"] for r in recs] == [False, True, False]
    assert {"trace_id", "probe", "ts", "request", "response", "status", "latency_s", "cache_hit"} <= recs[0].keys()


def test_cache_bypass_flag_and_errors_not_cached(settings):
    calls = []

    async def go():
        async with XrayClient(settings(), transport=transport([500, 500, 500, 200, 200], calls)) as c:
            first = await c.ask("q", probe="t")          # 3 attempts, all 500 -> not cached
            second = await c.ask("q", probe="t")         # miss -> 200, cached
        async with XrayClient(settings(), use_cache=False, transport=transport([200], calls)) as c:
            third = await c.ask("q", probe="t")          # --no-cache: goes to the network
        return first, second, third
    first, second, third = asyncio.run(go())
    assert (first.status, second.cache_hit, third.cache_hit) == (500, False, False) and len(calls) == 5


def test_adapter_config_drives_request_and_extraction(settings):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"data": {"out": ["ignored", "the answer"]}, "srcs": [1]})
    ad = AdapterConfig(ask_path="/v1/chat", question_field="input.query", extra_body={"stream": False},
                       answer_path="data.out.1", citations_path="srcs")

    async def go():
        async with XrayClient(settings(adapter=ad), transport=httpx.MockTransport(handler)) as c:
            return await c.ask("hi", probe="t")
    r = asyncio.run(go())
    assert seen == [{"stream": False, "input": {"query": "hi"}}]
    assert (r.answer, r.citations) == ("the answer", [1])


def test_replay_reproduces_recorded_responses(settings, tmp_path):
    calls = []

    async def record():
        async with XrayClient(settings(), TraceStore(tmp_path / "a"), transport=transport([200, 200], calls)) as c:
            return [await c.ask("q", probe="t", use_cache=False) for _ in range(2)]

    async def replay():
        async with XrayClient(settings(), replay=TraceStore.load(tmp_path / "a")) as c:
            return [await c.ask("q", probe="t") for _ in range(2)]
    orig, rep = asyncio.run(record()), asyncio.run(replay())
    assert [r.answer for r in rep] == [r.answer for r in orig] == ["a1", "a2"]


def test_total_deadline_bounds_a_slow_trickling_reply(settings):
    """A reply that keeps sending bytes slower than the deadline must still time out as a whole."""
    import asyncio as aio

    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    slow = FastAPI()

    async def trickle():
        for _ in range(50):
            yield b" "
            await aio.sleep(0.1)

    @slow.post("/ask")
    async def ask():
        return StreamingResponse(trickle(), media_type="application/json")

    async def go():
        async with XrayClient(settings(timeout_s=0.5, max_retries=0), transport=httpx.ASGITransport(app=slow)) as c:
            t0 = time.monotonic()
            r = await c.ask("q", probe="t", use_cache=False)
            return r, time.monotonic() - t0
    r, took = asyncio.run(go())
    assert r.status == 0 and r.error.startswith("timeout") and took < 2


def test_persistent_5xx_is_not_retried_again_until_a_success(settings):
    """DECISIONS 57: one request failing on every attempt stops 5xx retries; a 2xx re-arms them."""
    calls = []
    t = transport([500, 500, 500, 500, 500, 200, 503, 200], calls)

    async def go():
        async with XrayClient(settings(concurrency=1), transport=t) as c:
            return [await c.ask(f"q{i}", probe="t") for i in range(5)]
    rs = asyncio.run(go())
    assert [(r.status, r.attempts) for r in rs] == [(500, 3), (500, 1), (500, 1), (200, 1), (200, 2)]
    assert len(calls) == 8
