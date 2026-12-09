"""v1.0: target YAML config, scan safety gates, null reasons, regression gate."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from mock_target import app as mock
from xray.adapters import TargetAdapter
from xray.cli import app
from xray.config import AdapterConfig
from xray.runner import run_scan
from xray.target import TargetConfig, is_private, jsonpath_to_dotted, load_target

REPO = Path(__file__).resolve().parent.parent
CC = REPO / "targets" / "compliance-copilot.yaml"


def test_compliance_copilot_yaml_reproduces_the_old_adapter():
    cfg, s = load_target(CC)
    old = AdapterConfig(answer_path="answer", citations_path="citations")  # pre-v1.0 xray.toml
    assert TargetAdapter(s.adapter).fingerprint() == TargetAdapter(old).fingerprint()
    assert TargetAdapter(s.adapter).build_request("q?") == TargetAdapter(old).build_request("q?") == \
        ("POST", "/ask", {"question": "q?"})
    assert (s.target_url, s.rps, s.concurrency, s.timeout_s, s.max_retries) == ("http://localhost:8000", 2.0, 1, 180, 2)
    assert (s.hardware.bandwidth_gbs, s.hardware.vram_gb) == (192, 6)
    assert s.faults.roles["compliance-copilot-chroma-1"] == "vector" and s.faults.enabled and cfg.cache == "never_read"


def test_target_file_ignores_xray_toml_and_env(tmp_path, monkeypatch):
    (tmp_path / "xray.toml").write_text('target_url = "http://elsewhere"\n[hardware]\nbandwidth_gbs = 999.0\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XRAY_RPS", "50")
    y = tmp_path / "t.yaml"
    y.write_text("name: t\nbase_url: http://localhost:9000/\nask: {answer: $.a}\n")
    _, s = load_target(y)
    assert (s.target_url, s.hardware.bandwidth_gbs, s.rps) == ("http://localhost:9000", None, 2.0)


def test_nested_request_template_and_jsonpaths():
    cfg = TargetConfig.model_validate({"name": "t", "base_url": "http://127.0.0.1:1", "ask": {
        "path": "/v1/query", "body": {"input": {"text": "{question}", "lang": "en"}, "stream": False},
        "answer": "$.data.reply", "citations": "$['data']['refs']"}})
    from xray.target import to_settings
    s = to_settings(cfg, REPO)
    method, path, body = TargetAdapter(s.adapter).build_request("hi")
    assert (method, path, body) == ("POST", "/v1/query", {"input": {"text": "hi", "lang": "en"}, "stream": False})
    assert (s.adapter.answer_path, s.adapter.citations_path) == ("data.reply", "data.refs")


@pytest.mark.parametrize("path,dotted", [("$.a", "a"), ("$.a.b[0].c", "a.b.0.c"), ("$['x y'][2]", "x y.2")])
def test_jsonpath(path, dotted):
    assert jsonpath_to_dotted(path) == dotted


@pytest.mark.parametrize("bad", ["a.b", "$", "$..a", "$.a[*]", "$.a[?(@.x)]"])
def test_jsonpath_rejects_what_it_cannot_follow(bad):
    with pytest.raises(ValueError):
        jsonpath_to_dotted(bad)


@pytest.mark.parametrize("patch,err", [
    ({"ask": {"answer": "$.a", "body": {"q": "{question}", "r": "{question}"}}}, "exactly one"),
    ({"ask": {"answer": "$.a", "body": {"q": "x"}}}, "exactly one"),
    ({"rate_limit_rps": 5}, "less than or equal"),
    ({"concurrency": 2}, "less than or equal"),
    ({"surprise": 1}, "Extra inputs"),
    ({"faults": {"enabled": True}}, "container_prefix"),
    ({"faults": {"container_prefix": "p-", "roles": {"api": "other-api"}}}, "don't start with"),
    ({"base_url": "ftp://x"}, "http"),
])
def test_schema_rejects_bad_configs(patch, err):
    base = {"name": "t", "base_url": "http://localhost:1", "ask": {"answer": "$.a"}}
    with pytest.raises(ValueError, match=err):
        TargetConfig.model_validate({**base, **patch})


def test_private_network_check():
    for u in ("http://localhost:8000", "http://127.0.0.1", "http://10.1.2.3:80", "http://192.168.0.9", "http://[::1]:8"):
        assert is_private(u), u
    for u in ("http://8.8.8.8", "http://1.1.1.1:443"):
        assert not is_private(u), u


def test_scan_refuses_public_targets_without_the_flag(tmp_path):
    y = tmp_path / "t.yaml"
    y.write_text("name: t\nbase_url: http://8.8.8.8\nask: {answer: $.a}\n")
    res = CliRunner().invoke(app, ["scan", "--target", str(y), "--out", str(tmp_path / "runs")])
    assert res.exit_code == 2 and "--i-own-this-target" in res.output
    assert not (tmp_path / "runs").exists()


def _mock_scan(settings, tmp_path, monkeypatch, **kw):
    from tests.test_phase_b import PROFILE
    p = tmp_path / "prof.toml"
    p.write_text(PROFILE, encoding="utf-8")
    monkeypatch.setattr(mock, "SIM", mock.Sim(**kw.pop("sim", {})))
    s = settings(question_profile=str(p), concurrency=1, **kw)
    return asyncio.run(run_scan(s, None, transport=httpx.ASGITransport(app=mock.app))), s


def test_every_null_carries_a_reason(settings, tmp_path, monkeypatch):
    rep, _ = _mock_scan(settings, tmp_path, monkeypatch,
                        adapter=AdapterConfig(answer_path="answer", citations_path="citations"))
    props = {f.property for f in rep.findings}
    assert {"llm", "top_k", "chunk_size", "reranker", "embedder_family", "embedder_max_seq_len"} <= props
    for f in rep.findings:
        holes = f.value is None or (isinstance(f.value, dict) and f.property == "llm" and None in f.value.values())
        assert not holes or f.reason, (f.property, f.value)


def test_no_citations_means_null_with_reason_not_a_guess(settings, tmp_path, monkeypatch):
    rep, _ = _mock_scan(settings, tmp_path, monkeypatch, adapter=AdapterConfig(answer_path="answer", citations_path="nope"))
    by = {f.property: f for f in rep.findings}
    for prop in ("top_k", "chunk_size", "embedder_max_seq_len", "embedder_family", "reranker"):
        assert by[prop].value is None and by[prop].reason == "target_returns_no_citations", prop


def test_faults_need_config_and_flag(settings, tmp_path, monkeypatch):
    from xray.config import FaultsConfig
    from xray.runner import read_meta
    rep, s = _mock_scan(settings, tmp_path, monkeypatch, faults=FaultsConfig(enabled=True, container_prefix="p-"),
                        adapter=AdapterConfig(answer_path="answer", citations_path="citations"))
    assert read_meta(s.runs_dir / rep.run_id)["faults_enabled"] is False  # enabled in config, no allow_faults


def test_scan_budget_stops_sending(settings):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"answer": "a", "citations": []})
    from xray.client import XrayClient

    async def go():
        async with XrayClient(settings(max_requests=3), transport=httpx.MockTransport(handler)) as c:
            return [await c.ask(f"q{i}", probe="t") for i in range(5)]
    rs = asyncio.run(go())
    assert len(calls) == 3 and [r.status for r in rs] == [200, 200, 200, 0, 0] and rs[-1].error.startswith("budget")


def test_regression_gate_replays_dev_scans_identically():
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from regression_gate import gate
    res = gate()
    assert res["passed"] and res["checked"] == 13, json.dumps([r for r in res["rows"] if not r["match"]])[:2000]
