"""Phase A2 fixes: per-probe retries + per-attempt traces, cache bypass for latency, streaming, target-cache
detection, question profiles, tokenizer, uncalibrated labels."""
import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from mock_target import app as mock
from xray import tokens
from xray.adapters import TargetAdapter, stream_events
from xray.client import XrayClient
from xray.config import AdapterConfig, load_profile
from xray.findings import Finding, Report
from xray.probes.base import REGISTRY, Probe
from xray.probes.baseline import Baseline
from xray.trace import TraceStore


class FaultProbe(Probe):
    name, version, properties_targeted, max_retries = "_t_fault", "0", ("reranker",), 0


class LatencyProbe(Probe):
    name, version, properties_targeted = "_t_latency", "0", ("latency_profile",)


def _statuses(statuses, calls):
    it = iter(statuses)

    def handler(req):
        calls.append(1)
        return httpx.Response(next(it), json={"answer": f"a{len(calls)}", "citations": []})
    return httpx.MockTransport(handler)


def test_fault_probe_gets_zero_retries_default_probe_gets_settings(settings):
    calls = []

    async def go():
        async with XrayClient(settings(), transport=_statuses([503, 503, 503, 200], calls)) as c:
            return await c.ask("q", probe="_t_fault"), await c.ask("q2", probe="other")
    fault, other = asyncio.run(go())
    assert (fault.status, fault.attempts) == (503, 1)
    assert (other.status, other.attempts) == (200, 3) and len(calls) == 4


def test_every_attempt_traced_and_replay_uses_final_only(settings, tmp_path):
    calls = []

    async def record():
        async with XrayClient(settings(), TraceStore(tmp_path / "a"), transport=_statuses([502, 500, 200], calls)) as c:
            return await c.ask("q", probe="t")
    r = asyncio.run(record())
    recs = TraceStore.load(tmp_path / "a")
    assert [(x["status"], x["attempt"], x["final"]) for x in recs] == [(502, 1, False), (500, 2, False), (200, 3, True)]
    assert recs[-1]["trace_id"] == r.trace_id and all(x["attempts"] == 3 for x in recs)

    async def replay():
        async with XrayClient(settings(), replay=recs) as c:
            return await c.ask("q", probe="t")
    rep = asyncio.run(replay())
    assert (rep.status, rep.answer) == (200, r.answer)


def test_latency_probe_never_reads_cache(settings):
    calls = []

    async def go():
        async with XrayClient(settings(), transport=_statuses([200] * 3, calls)) as c:
            await c.ask("q", probe="t")                     # fills the cache
            return await c.ask("q", probe="t"), await c.ask("q", probe="_t_latency")
    cached, lat = asyncio.run(go())
    assert cached.cache_hit and not lat.cache_hit and len(calls) == 2


def test_latency_stats_exclude_cache_hits():
    def r(lat, hit):
        return SimpleNamespace(ok=True, answer="x" * int(lat * 400), latency_s=lat, cache_hit=hit, ttfb_s=lat,
                               streamed=False, chunk_times_s=[lat], trace_id="t", citations=None)
    f = Baseline().latency([r(0.5, False), r(1.0, False), r(0.001, True)], 1)
    assert f.value["n"] == 2 and f.value["min_s"] == 0.5


def test_stream_events_parsing():
    sse = 'event: m\ndata: {"delta": "Hel"}\n\ndata: {"delta": "lo"}\r\n\r\n: comment\n\ndata: line1\ndata: line2\n\ndata: [DONE]\n\n'
    assert stream_events(sse, "text/event-stream") == [{"delta": "Hel"}, {"delta": "lo"}, "line1\nline2"]
    nd = '{"token": "a"}\n{"token": "b", "sources": [1]}\n'
    ad = TargetAdapter(AdapterConfig())
    e = ad.extract_stream(stream_events(nd, "application/x-ndjson"))
    assert (e.answer, e.citations) == ("ab", [1])
    oa = [{"choices": [{"delta": {"content": "x"}}]}, {"choices": [{"delta": {"content": "y"}}]}]
    assert ad.extract_stream(oa).answer == "xy"


@pytest.fixture
def live_mock():
    """The mock served by a real uvicorn on a free port (ASGITransport buffers bodies, so no chunk timing)."""
    import uvicorn
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(mock.app, log_level="warning"))
    th = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    for _ in range(500):
        if server.started:
            break
        time.sleep(0.01)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    server.should_exit = True
    th.join(5)


def test_streaming_reply_parsed_with_chunk_timing(settings, live_mock, tmp_path):
    q = "What is GST in India today?"
    ad = AdapterConfig(extra_body={"stream": True}, citations_path="refs")

    async def go():
        async with XrayClient(settings(target_url=live_mock, adapter=ad), TraceStore(tmp_path / "s")) as c:
            return await c.ask(q, probe="t", use_cache=False)
    r = asyncio.run(go())
    text, refs = mock.make_answer(q)
    assert r.streamed and r.answer == text and r.citations == refs
    n_words = len(text.split())
    assert len(r.chunk_times_s) >= n_words / 2          # arrives in many chunks, not one buffer
    assert r.ttfb_s < r.latency_s / 2                   # first byte well before the end
    assert r.chunk_times_s == sorted(r.chunk_times_s)
    assert TraceStore.load(tmp_path / "s")[0]["chunk_times_s"] == r.chunk_times_s


def _run_baseline(s):
    async def go():
        async with XrayClient(s, transport=httpx.ASGITransport(app=mock.app)) as c:
            return await Baseline().run(c)
    return {f.property: f for f in asyncio.run(go())}


def test_target_cache_separated_from_temperature_zero(settings, monkeypatch):
    s = settings(adapter=AdapterConfig(answer_path="result.text", citations_path="refs"), concurrency=2)
    monkeypatch.setattr(mock, "TARGET_CACHE", True)
    monkeypatch.setattr(mock, "_cache", {})
    det = _run_baseline(s)["determinism"].value
    assert det["deterministic"] and det["cause"] == "target_response_cache"
    assert all(x < 0.5 for x in det["repeat_latency_ratio"])


def test_question_profile_from_config(settings, tmp_path):
    default = load_profile("india_tax")
    assert "What is GST?" in default["in_short"] and len(default["determinism"]) == 3
    p = tmp_path / "mine.toml"
    p.write_text('determinism = ["What is tax?"]\nin_a = ["What is tax?", "What is GST?", "What is RBI?"]\n'
                 'ood_a = ["Who won?", "What is a cat?"]\n', encoding="utf-8")
    s = settings(adapter=AdapterConfig(answer_path="result.text", citations_path="refs"), question_profile=str(p))
    by = _run_baseline(s)
    assert by["latency_profile"].value["n"] == 5 and by["out_of_corpus_behavior"].value["ood_counts"] == {"refuse": 2}
    bad = tmp_path / "bad.toml"
    bad.write_text('in_a = ["x"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="determinism"):
        load_profile(str(bad))


def test_tokenizer_offline_and_fallback(monkeypatch, tmp_path):
    tokens._encoder.cache_clear()
    assert tokens.tokenizer_name() == "tiktoken cl100k_base"
    assert tokens.count_tokens("What is GST under Indian law?") == 7
    monkeypatch.setattr(tokens, "ENC_DIR", tmp_path)  # encoding file missing -> chars/4, no download attempt
    tokens._encoder.cache_clear()
    try:
        assert tokens.tokenizer_name() == "chars/4 fallback" and tokens.count_tokens("abcdefgh") == 2
    finally:
        monkeypatch.undo()
        tokens._encoder.cache_clear()


def test_confidence_labelled_uncalibrated(capsys):
    from datetime import datetime, timezone

    from xray.cli import _print
    rep = Report(target="t", run_id="r", started_at=datetime.now(timezone.utc),
                 findings=[Finding(property="llm", value=1, confidence=0.5, method="m", evidence=["x"])])
    assert rep.confidence_scale.startswith("uncalibrated") and "uncalibrated" in rep.model_dump_json()
    _print(rep)
    assert "confidence 0.50 (uncalibrated)" in capsys.readouterr().out


def teardown_module():
    for n in ("_t_fault", "_t_latency"):
        REGISTRY.pop(n, None)


def test_baseline_replay_reproduces_findings(settings, tmp_path):
    s = settings(adapter=AdapterConfig(answer_path="result.text", citations_path="refs"))

    async def record():
        async with XrayClient(s, TraceStore(tmp_path / "r"), transport=httpx.ASGITransport(app=mock.app)) as c:
            return await Baseline().run(c)

    async def replay():
        async with XrayClient(s, replay=TraceStore.load(tmp_path / "r")) as c:  # no transport: network would fail
            return await Baseline().run(c)
    a, b = asyncio.run(record()), asyncio.run(replay())
    assert [(f.property, f.value) for f in a] == [(f.property, f.value) for f in b]
