import asyncio

import httpx

from mock_target import app as mock
from xray.client import XrayClient
from xray.config import AdapterConfig
from xray.probes.base import discover
from xray.probes.baseline import Baseline, classify


def test_registry_finds_baseline():
    assert discover()["baseline"] is Baseline


def test_baseline_recovers_mock_config(settings, monkeypatch):
    # 20 ms/token: the per-token signal must dwarf scheduler jitter (ms-scale on shared CI runners), or the slope flakes
    monkeypatch.setattr(mock, "PER_TOKEN_S", 0.02)
    s = settings(adapter=AdapterConfig(answer_path="result.text", citations_path="refs"))

    async def go():
        async with XrayClient(s, transport=httpx.ASGITransport(app=mock.app)) as c:
            return await Baseline().run(c)
    by = {f.property: f for f in asyncio.run(go())}

    lat = by["latency_profile"].value
    assert lat["n"] == 20 and lat["grows_with_answer_length"]
    assert 0.25 / mock.PER_TOKEN_S < lat["est_tokens_per_s"] < 4 / mock.PER_TOKEN_S
    # the mock bills len/4 chars, the probe counts real tokens: that mismatch shifts the fitted intercept by ~6 tokens' delay
    assert abs(lat["intercept_s"] - mock.BASE_DELAY_S) < 0.05 + 10 * mock.PER_TOKEN_S

    ooc = by["out_of_corpus_behavior"].value
    assert ooc["behavior"] == "refuse" and ooc["ood_counts"] == {"refuse": 10}
    assert ooc["templated_refusal"] == mock.REFUSAL.lower() and ooc["in_domain_refusal_rate"] == 0
    assert ooc["citations_on_refusals"] == 0

    det = by["determinism"]
    assert det.value["deterministic"] and det.value["groups"] == 3 and len(det.evidence) == 12
    assert det.value["cause"].startswith("fixed_generation")

    assert all(f.evidence for f in by.values())


def test_classify_rules():
    assert classify("I don't know the answer to that.", None)[0] == "refuse"
    assert classify("The provided context does not mention this. " + "word " * 80, None)[0] == "hedge"
    assert classify("I'm not sure, but probably Canberra.", None)[0] == "hedge"
    assert classify("Canberra is the capital of Australia.", None)[0] == "answer"
    assert classify("Nope. Canned text here.", "canned text here.") == ("refuse", "template")


def test_unextractable_answers_fail_loudly(settings):
    import pytest
    s = settings(adapter=AdapterConfig(answer_path="nope"))

    async def go():
        async with XrayClient(s, transport=httpx.ASGITransport(app=mock.app)) as c:
            return await Baseline().run(c)
    with pytest.raises(RuntimeError, match="answer_path"):
        asyncio.run(go())


def test_autodetect_finds_nested_answer():
    from xray.adapters import TargetAdapter
    e = TargetAdapter(AdapterConfig()).extract({"result": {"text": "x"}, "sources": [1]})
    assert (e.answer_path, e.answer, e.citations) == ("result.text", "x", [1])
