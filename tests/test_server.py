"""Every API endpoint and dashboard page, against the mock target (no network)."""
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from mock_target import app as mock
from xray.config import AdapterConfig, ServerConfig
from xray.server.app import create_app

MANIFEST = {"preset": "mock", "pipeline": {
    "chunking": {"size_tokens": 512}, "embedding": {"model": "BAAI/bge-small-en-v1.5"},
    "retrieval": {"top_k": 8, "reranker": "none"},
    "generation": {"llm": "llama3.1", "refusal_string": mock.REFUSAL}}, "chunks": {}}


@pytest.fixture
def client(settings, tmp_path):
    (tmp_path / "gt").mkdir()
    (tmp_path / "gt" / "mock.json").write_text(json.dumps(MANIFEST))
    s = settings(target_url="http://mock", adapter=AdapterConfig(answer_path="result.text", citations_path="refs"),
                 server=ServerConfig(allowed_targets=["http://mock/"], manifests_dir=tmp_path / "gt",
                                     db_path=tmp_path / "runs" / "index.sqlite", max_queued_scans=3))
    app = create_app(s, transport_factory=lambda: httpx.ASGITransport(app=mock.app))
    with TestClient(app) as c:
        yield c


def _wait(c, run_id, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/runs/{run_id}").json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.1)
    raise AssertionError("scan did not finish")


@pytest.fixture
def done_run(client):
    r = client.post("/api/runs", json={"target_url": "http://mock", "probes": ["baseline"], "preset_label": "base",
                                       "manifest_path": "mock.json"})
    assert r.status_code == 202, r.text
    run = _wait(client, r.json()["id"])
    assert run["status"] == "done", run
    return run


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_rejects_targets_outside_allowlist_and_bad_input(client):
    assert client.post("/api/runs", json={"target_url": "http://evil.example"}).status_code == 403
    assert client.post("/api/runs", json={"target_url": "http://mock", "probes": ["nope"]}).status_code == 422
    for bad in ("../secrets.json", "/etc/passwd", "missing.json"):
        r = client.post("/api/runs", json={"target_url": "http://mock", "manifest_path": bad})
        assert r.status_code == 400, bad


def test_run_lifecycle_findings_score_events(client, done_run):
    rid = done_run["id"]
    assert done_run["findings"] >= 3 and done_run["requests"] > 0 and done_run["label"] == "base"
    assert done_run["accuracy"] is not None
    assert [r["id"] for r in client.get("/api/runs").json()] == [rid]
    assert client.get("/api/runs", params={"label": "other"}).json() == []
    rep = client.get(f"/api/runs/{rid}/findings").json()
    assert {f["property"] for f in rep["findings"]} >= {"out_of_corpus_behavior", "latency_profile", "determinism"}
    sc = client.get(f"/api/runs/{rid}/score").json()
    assert sc["properties"]["out_of_corpus_behavior"]["verdict"] == "correct"   # mock's exact refusal recovered
    assert sc["properties"]["top_k"]["verdict"] == "no_answer"                   # baseline doesn't guess top_k
    body = client.get(f"/api/runs/{rid}/events").text
    evs = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    types = [e["type"] for e in evs]
    assert "probe_start" in types and "request" in types and evs[-1] == {**evs[-1], "type": "status", "status": "done"}
    tid = rep["findings"][0]["evidence"][0]
    t = client.get(f"/api/traces/{tid}").json()
    assert t["run_id"] == rid and t["trace"]["trace_id"] == tid
    assert client.get(f"/api/traces/{tid}", params={"run_id": rid}).status_code == 200


def test_not_found_and_unscored(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/traces/nope").status_code == 404
    r = client.post("/api/runs", json={"target_url": "http://mock", "probes": ["baseline"]})
    run = _wait(client, r.json()["id"])
    assert client.get(f"/api/runs/{run['id']}/score").status_code == 404


def test_pages_render(client, done_run):
    rid = done_run["id"]
    tid = client.get(f"/api/runs/{rid}/findings").json()["findings"][0]["evidence"][0]
    for url in ("/", "/ui/runs-table", "/scan/new", f"/runs/{rid}", f"/runs/{rid}/chaos", "/scorecard",
                f"/compare?a={rid}&b={rid}", f"/ui/traces/{tid}?run_id={rid}", "/docs", "/openapi.json"):
        r = client.get(url)
        assert r.status_code == 200, url
    assert "out_of_corpus_behavior" in client.get(f"/runs/{rid}").text
    assert "base" in client.get("/scorecard").text
    r = client.post("/scan/new", data={"target_url": "http://mock", "probes": ["baseline"]}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/runs/")
    _wait(client, r.headers["location"].rsplit("/", 1)[1])
    r = client.post("/scan/new", data={"target_url": "http://evil"}, follow_redirects=False)
    assert "error=" in r.headers["location"]


def test_static_report_is_self_contained(client, done_run):
    from xray.report import render_html
    s = client.app.state.settings
    html = render_html(s, done_run["id"])
    assert "out_of_corpus_behavior" in html and "correct" in html
    assert "<script" not in html and 'href="http' not in html and 'src="' not in html


def test_index_rebuilds_from_disk(client, done_run, settings):
    """A fresh server over the same runs dir with an empty index lists the CLI/old runs again."""
    s = client.app.state.settings
    s2 = s.model_copy(update={"server": s.server.model_copy(update={"db_path": s.server.db_path.with_name("new.sqlite")})})
    app2 = create_app(s2)
    with TestClient(app2) as c2:
        runs = c2.get("/api/runs").json()
    assert done_run["id"] in [r["id"] for r in runs]


def test_server_scans_never_read_the_cache(client):
    """Same target URL, second scan of a cacheable probe: every reply must be fresh (the preset behind a URL changes)."""
    for _ in range(2):
        run = _wait(client, client.post("/api/runs", json={"target_url": "http://mock", "probes": ["llm"]}).json()["id"])
    s = client.app.state.settings
    lines = (s.runs_dir / run["id"] / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines and not any(json.loads(line)["cache_hit"] for line in lines)
