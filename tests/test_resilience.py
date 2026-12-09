"""xray.resilience: every experiment's verdict logic. End to end on the mock target (Sim) driven by the fake docker,
plus synthetic timelines for the branches the mock can't produce. The mock's pauses are 0.3 s, so these tests scale
Rules.slow_s down; the real defaults are checked once (DECISIONS 81)."""
import asyncio

import httpx
import pytest

from mock_target import app as mock
from tests.test_phase_a2 import live_mock as live_mock  # noqa: F401 - pytest fixture
from tests.test_phase_b import FakeDocker, _fault_settings
from tests.test_phase_b import sim as sim  # noqa: F401 - pytest fixture
from xray.client import XrayClient
from xray.probes.chaos import Chaos
from xray.resilience import INCONCLUSIVE, Rules, aggregate, analyze, coverage, severity
from xray.resilience import timeline as tlm
from xray.resilience.timeline import Req, Timeline, Window
from xray.trace import TraceStore

FAST = Rules(slow_s=0.2)  # mock scale: 0.3 s pauses


def chaos_run(s, tmp_path):
    """Run the chaos probe against the mock with the fake docker; return the run's timeline."""
    async def go():
        async with XrayClient(s, TraceStore(tmp_path / "run"), transport=httpx.ASGITransport(app=mock.app)) as c:
            ch = Chaos()
            ch.runner = FakeDocker()
            await ch.run(c)
    asyncio.run(go())
    return tlm.load(tmp_path / "run" / "faults.jsonl", tmp_path / "run" / "traces.jsonl", s)


def verdicts(tl, rules=FAST):
    return {o.experiment: o.verdict for o in analyze(tl, "r1", "mock", rules)}


def test_rules_defaults_are_the_logged_ones():
    r = Rules()
    assert (r.slow_s, r.health_gap_s, r.open_eps_s, r.reach_frac) == (10.0, 30.0, 0.5, 0.9)
    assert severity("health_honesty", "ok_while_every_ask_fails") == "problem"
    assert severity("vector_pause", "hangs_until_restored") == "warning"
    assert severity("control_pause", INCONCLUSIVE) == "info"


def test_mock_embedding_elsewhere(sim, tmp_path):
    """Embedding in the API: a vector-store pause hangs the question; with the model server stopped it still reaches
    the vector store and the refusal works; the control (mlflow) also blocks answers in the mock."""
    tl = chaos_run(_fault_settings(sim()), tmp_path)
    v = verdicts(tl)
    assert v["vector_pause"] == "hangs_until_restored"
    assert v["vector_recovery"] == "recovers_fast"
    assert v["llm_stop"] == "fails_fast"
    assert v["llm_stop_refusal"] == "refusal_still_works"
    assert v["llm_stop_vector_pause"] == "reaches_vector_store"
    assert v["llm_recovery"] == "recovers_fast"
    assert v["api_restart"] == "back_fast"
    assert v["api_cold_start"] == "slow_cold_start"   # Sim.cold_s = 0.5 s > 0.2 s
    assert v["control_pause"] == "blocks"              # the mock waits on the "log" container
    assert v["health_honesty"] == "ok_while_some_asks_fail"  # mock /health is always ok, even with the LLM down


def test_mock_embedding_in_model_server_and_honest_health(sim, tmp_path):
    tl = chaos_run(_fault_settings(sim(embed_in_llm_server=True, cold_s=0.0, health_checks_llm=True)), tmp_path)
    v = verdicts(tl)
    assert v["llm_stop_vector_pause"] == "fails_before_vector_store"
    assert v["llm_stop_refusal"] == "refusal_fails_too"
    assert v["api_cold_start"] == "small_cold_start"
    assert v["health_honesty"] == "honest"


def test_real_thresholds_on_the_mock(sim, tmp_path):
    """With the real 10 s rule, a 0.3 s pause is no hang and nothing is slow."""
    tl = chaos_run(_fault_settings(sim()), tmp_path)
    v = verdicts(tl, Rules())
    assert v["vector_pause"] == "short_wait" and v["api_cold_start"] == "small_cold_start"
    assert v["llm_stop"] == "fails_fast" and v["vector_recovery"] == "recovers_fast"


def test_chaos_sends_health_inside_the_stop_window(sim, tmp_path):
    tl = chaos_run(_fault_settings(sim()), tmp_path)
    stop = next(w for w in tl.windows if w.action == "stop")
    hs = tl.inside(stop, "health")
    assert len(hs) == 1 and hs[0].start < min(r.start for r in tl.inside(stop, "ask"))


# ---------------- synthetic timelines ----------------
def W(fid, action, role, start, end, parent=None, **obs):
    return Window(fid, action, f"c-{role}", role, start, end, obs, None, parent)


def R(tid, kind, status, start, latency, fault=None, ood=False):
    return Req(tid, "chaos", kind, status, latency, start, start + latency, None if status else "timeout: X", fault,
               "q", ood, False)


def base_ok():
    return [R("b1", "health", 200, 0, 0.01), R("b2", "ask", 200, 1, 2.0)]


@pytest.mark.parametrize("ask,verdict", [
    (R("a", "ask", 500, 101, 0.5, "p"), "fails_fast"),
    (R("a", "ask", 504, 101, 15.0, "p"), "slow_failure"),
    (R("a", "ask", 0, 101, 25.0, "p"), "slow_failure"),        # no response, outlived the pause
    (R("a", "ask", 200, 101, 3.0, "p"), "unaffected"),
    (R("a", "ask", 200, 101, 21.0, "p"), "hangs_until_restored"),
])
def test_vector_pause_verdicts(ask, verdict):
    tl = Timeline([W("p", "pause", "vector", 100, 120)], sorted([*base_ok(), ask], key=lambda r: r.start))
    assert verdicts(tl, Rules())["vector_pause"] == verdict


def test_vector_recovery_slow_and_missing():
    w = W("p", "pause", "vector", 100, 120)
    slow = Timeline([w], [*base_ok(), R("a", "ask", 500, 101, 0.5, "p"), R("n", "ask", 200, 125, 10.0)])
    assert verdicts(slow, Rules())["vector_recovery"] == "recovers_slowly"           # first answer 15 s after unpause
    nxt = Timeline([w, W("q", "restart", "api", 125, 130)], [*base_ok(), R("a", "ask", 500, 101, 0.5, "p"),
                                                          R("f", "ask", 500, 121, 0.5)])
    assert verdicts(nxt, Rules())["vector_recovery"] == "no_answer_before_next_fault"


def test_llm_stop_verdicts():
    w = W("s", "stop", "llm", 100, 160, reload_extra_s=50.6)
    slow = Timeline([w], [*base_ok(), R("a", "ask", 500, 101, 4.0, "s"), R("b", "ask", 500, 106, 12.0, "s"),
                          R("o", "ask", 200, 120, 0.5, "s", ood=True), R("n", "ask", 200, 170, 60.0)])
    v = verdicts(slow, Rules())
    assert v["llm_stop"] == "slow_failure" and v["llm_stop_refusal"] == "refusal_still_works"
    assert v["llm_recovery"] == "recovers_slowly"                                     # 70 s after the start
    rec = next(o for o in analyze(slow, "r", "p", Rules()) if o.experiment == "llm_recovery")
    assert rec.numbers["reload_extra_s"] == 50.6
    some_ok = Timeline([w], [*base_ok(), R("a", "ask", 200, 101, 4.0, "s"), R("b", "ask", 500, 106, 1.0, "s")])
    assert verdicts(some_ok, Rules())["llm_stop"] == "answers_without_model_server"


def test_api_restart_verdicts():
    w = W("r", "restart", "api", 100, 140)
    slow = Timeline([w], [*base_ok(), R("h1", "health", 0, 101, 0.1, "r"), R("h2", "health", 200, 125, 0.1, "r"),
                          R("a1", "ask", 200, 126, 30.0, "r"), R("a2", "ask", 200, 160, 2.0)])
    v = verdicts(slow, Rules())
    assert v["api_restart"] == "back_slowly" and v["api_cold_start"] == "slow_cold_start"   # 25 s; +28 s
    never = Timeline([w], [*base_ok(), R("h1", "health", 0, 101, 0.1, "r"), R("h2", "health", 503, 130, 0.1, "r")])
    assert verdicts(never, Rules())["api_restart"] == "never_healthy"
    assert severity("api_restart", "never_healthy") == "problem"
    bad_first = Timeline([w], [*base_ok(), R("h", "health", 200, 102, 0.1, "r"), R("a", "ask", 500, 103, 0.2, "r")])
    assert verdicts(bad_first, Rules())["api_cold_start"] == "first_answer_fails"


@pytest.mark.parametrize("ask,verdict", [
    (R("a", "ask", 200, 101, 2.0, "c"), "no_effect"),
    (R("a", "ask", 200, 101, 19.8, "c"), "blocks"),
    (R("a", "ask", 500, 101, 0.2, "c"), "effect"),
])
def test_control_verdicts(ask, verdict):
    tl = Timeline([W("c", "pause", "other", 100, 120)], [*base_ok(), ask])
    assert verdicts(tl, Rules())["control_pause"] == verdict


def test_nested_pause_under_stop():
    stop, inner = W("s", "stop", "llm", 100, 160), W("v", "pause", "vector", 120, 130, parent="s")
    reach = Timeline([stop, inner], [*base_ok(), R("a", "ask", 500, 120, 14.0, "v")])
    assert verdicts(reach, Rules())["llm_stop_vector_pause"] == "reaches_vector_store"
    slow_4xx = Timeline([stop, inner], [*base_ok(), R("a", "ask", 404, 120, 14.0, "v")])
    assert "llm_stop_vector_pause" not in verdicts(slow_4xx, Rules())
    fast = Timeline([stop, inner], [*base_ok(), R("a", "ask", 500, 120, 4.0, "v")])
    assert verdicts(fast, Rules())["llm_stop_vector_pause"] == "fails_before_vector_store"
    assert "vector_pause" not in verdicts(fast, Rules())  # a nested pause is not the plain vector-store experiment


def test_broken_target_health_problem_and_inconclusive_faults():
    """The phase-b v3 pattern: /health ok, every /ask 500 even without faults."""
    tl = Timeline([W("c", "pause", "other", 100, 120)],
                  [R("h1", "health", 200, 0, 0.01), R("a1", "ask", 500, 1, 0.2), R("h2", "health", 200, 10, 0.01),
                   R("a2", "ask", 500, 11, 0.2), R("a3", "ask", 500, 101, 0.2, "c")])
    v = verdicts(tl, Rules())
    assert v["health_honesty"] == "ok_while_every_ask_fails" and v["control_pause"] == INCONCLUSIVE
    ob = next(o for o in analyze(tl, "r", "p", Rules()) if o.experiment == "health_honesty")
    assert ob.severity == "problem" and ob.numbers["n_ok_while_failing"] == 2


def test_health_pairs_need_the_same_fault_state_and_gap():
    # /health ok before a fault started, the /ask failed inside the fault: not a disagreement
    tl = Timeline([W("s", "stop", "llm", 100, 160)], [*base_ok(), R("h", "health", 200, 99, 0.01),
                                                     R("a", "ask", 500, 101, 1.0, "s")])
    assert verdicts(tl, Rules())["health_honesty"] == "untested"
    old = Timeline([], [R("h", "health", 200, 0, 0.01), R("a", "ask", 200, 1, 1), R("b", "ask", 500, 100, 1.0)])
    assert verdicts(old, Rules())["health_honesty"] == "untested"   # /health 99 s earlier says nothing


def test_aggregate_coverage_and_ranges():
    tl1 = Timeline([W("p", "pause", "vector", 100, 120)], [*base_ok(), R("a", "ask", 200, 101, 21.0, "p")])
    tl2 = Timeline([W("p", "pause", "vector", 100, 130)], [*base_ok(), R("a", "ask", 200, 101, 31.0, "p")])
    obs = analyze(tl1, "r1", "default", Rules()) + analyze(tl2, "r2", "h1", Rules())
    f = {x["id"]: x for x in aggregate(obs, ["default", "h1"])}["vector_pause.hangs_until_restored"]
    assert f["presets"] == ["default", "h1"] and f["coverage"] == "every evaluation preset (2/2)"
    assert f["run_ids"] == ["r1", "r2"] and f["severity"] == "warning" and "19–29 s after it was sent" in f["observation"]
    assert f["evidence"][0] == {"run_id": "r1", "fault_id": "p", "traces": ["a"]}
    assert coverage(["h3"], ["default", "h1", "h3"], 1) == "one evaluation preset only (h3) (one run)"
    assert coverage(["phase-b v3"], ["default"], 1) == "no evaluation preset; only phase-b v3 (one run)"
    assert f["eval_runs"] == "2/2"


def test_restart_without_health_path_uses_the_asks():
    """No /health at all: the probe polls with /ask, so a 2xx /ask in the window means healthy (not never_healthy)."""
    w = W("r", "restart", "api", 100, 140)
    tl = Timeline([w], [R("b", "ask", 200, 1, 2.0), R("p1", "ask", 0, 101, 0.1, "r"), R("p2", "ask", 200, 104, 2.0, "r"),
                        R("a1", "ask", 200, 107, 3.0, "r"), R("a2", "ask", 200, 111, 2.5)])
    v = verdicts(tl, Rules())
    assert v["api_restart"] == "back_fast" and v["api_cold_start"] == "small_cold_start"
    # the slow cold start lands on the poll itself: it must still count (poll vs the next answer)
    slow = Timeline([w], [R("b", "ask", 200, 1, 2.0), R("p1", "ask", 0, 101, 0.1, "r"),
                          R("p2", "ask", 200, 102, 25.0, "r"), R("a1", "ask", 200, 128, 3.0, "r")])
    assert verdicts(slow, Rules())["api_cold_start"] == "slow_cold_start"
    f = {x["id"]: x for x in aggregate(analyze(slow, "r", "p", Rules()))}["api_restart.back_slowly"]
    assert f["observation"].startswith("/ask answered 2xx only")


def test_no_verdict_without_evidence():
    """Nothing asked after a restore -> no recovery verdict; a 4xx under the nested pause -> no verdict."""
    stop, inner = W("s", "stop", "llm", 100, 160), W("v", "pause", "vector", 120, 130, parent="s")
    tl = Timeline([stop, inner], [*base_ok(), R("a", "ask", 500, 101, 1.0, "s"), R("x", "ask", 400, 121, 0.1, "v")])
    v = verdicts(tl, Rules())
    assert "llm_recovery" not in v and "llm_stop_vector_pause" not in v and v["llm_stop"] == "fails_fast"


def test_a_broken_fault_log_does_not_crash_the_scan(settings, tmp_path, monkeypatch):
    from xray import runner
    events = []
    monkeypatch.setattr("xray.resilience.write_run", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad line")))
    s = _fault_settings(settings(runs_dir=tmp_path))
    rep = asyncio.run(runner.run_scan(s, ["baseline"], allow_faults=True, on_event=events.append,
                                      transport=httpx.ASGITransport(app=mock.app)))
    assert rep.run_id and {"type": "resilience_error", "detail": "ValueError: bad line"} in events


def test_committed_reports_are_current():
    """docs/results/v1.0/resilience.json/.md and docs/history/CHAOS_INVENTORY.md are what the scripts write now."""
    import json
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    import chaos_inventory
    import resilience_report
    d = resilience_report.build()
    committed = json.loads((root / "docs/results/v1.0/resilience.json").read_text(encoding="utf-8"))
    assert json.loads(json.dumps(d, ensure_ascii=False)) == committed
    assert resilience_report.markdown(d) == (root / "docs/results/v1.0/resilience.md").read_text(encoding="utf-8")
    assert chaos_inventory.render() == (root / "docs/history/CHAOS_INVENTORY.md").read_text(encoding="utf-8")


# ---------------- CLI: xray chaos / scan --allow-faults / report ----------------
def _mock_target_yaml(tmp_path, url, enabled=True):
    from tests.test_phase_b import PROFILE
    (tmp_path / "prof.toml").write_text(PROFILE, encoding="utf-8")
    y = tmp_path / "t.yaml"
    y.write_text(f"name: mock\nbase_url: {url}\nask: {{path: /ask, body: {{question: '{{question}}'}}, answer: $.answer, "
                 f"citations: $.citations}}\nquestions: prof.toml\nconcurrency: 1\ncache: never_read\n"
                 f"faults: {{enabled: {str(enabled).lower()}, container_prefix: proj-, pause_s: 0.3, "
                 "health_timeout_s: 5}\n", encoding="utf-8")
    return y


@pytest.fixture
def fake_docker(monkeypatch):
    monkeypatch.setattr(mock, "STATE", {"paused": set(), "stopped": set(), "cold": False})
    monkeypatch.setattr(mock, "SIM", mock.Sim())
    fake = FakeDocker()
    monkeypatch.setattr(Chaos, "runner", fake)
    return fake


def test_cli_chaos_writes_resilience_and_report(live_mock, fake_docker, tmp_path):
    import json

    from typer.testing import CliRunner

    from xray.cli import app
    res = CliRunner().invoke(app, ["chaos", "--target", str(_mock_target_yaml(tmp_path, live_mock)), "--allow-faults",
                                   "--out", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    (run,) = (tmp_path / "runs").iterdir()
    d = json.loads((run / "resilience.json").read_text(encoding="utf-8"))
    assert {f["experiment"] for f in d["findings"]} >= {"vector_pause", "llm_stop", "api_restart", "health_honesty"}
    assert all(f["run_ids"] == [run.name] and f["evidence"] for f in d["findings"])
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "<h2>Resilience" in html and "Chaos timeline" in html and "<script" not in html
    assert json.loads((run / "meta.json").read_text(encoding="utf-8"))["probes"] == ["chaos"]
    assert "resilience (observed on this app" in res.output
    assert all(c[0] in ("ps", "pause", "unpause", "stop", "start", "restart") for c in fake_docker.calls)
    assert not mock.STATE["paused"] and not mock.STATE["stopped"]   # every fault undone


@pytest.mark.parametrize("enabled,flag", [(True, False), (False, True), (False, False)])
def test_cli_chaos_needs_flag_and_config(live_mock, fake_docker, tmp_path, enabled, flag):
    from typer.testing import CliRunner

    from xray.cli import app
    args = ["chaos", "--target", str(_mock_target_yaml(tmp_path, live_mock, enabled)), "--out", str(tmp_path / "runs")]
    res = CliRunner().invoke(app, args + (["--allow-faults"] if flag else []))
    assert res.exit_code == 2 and "--allow-faults" in res.output
    assert fake_docker.calls == [] and not (tmp_path / "runs").exists()


def test_cli_chaos_refuses_public_targets(fake_docker, tmp_path):
    from typer.testing import CliRunner

    from xray.cli import app
    res = CliRunner().invoke(app, ["chaos", "--target", str(_mock_target_yaml(tmp_path, "http://8.8.8.8")),
                                   "--allow-faults", "--out", str(tmp_path / "runs")])
    assert res.exit_code == 2 and "--i-own-this-target" in res.output
    assert fake_docker.calls == [] and not (tmp_path / "runs").exists()


def test_cli_scan_with_faults_writes_resilience_without_does_not(live_mock, fake_docker, tmp_path):
    from typer.testing import CliRunner

    from xray.cli import app
    y = _mock_target_yaml(tmp_path, live_mock)
    for flag, out in ((["--allow-faults"], "a"), ([], "b")):
        res = CliRunner().invoke(app, ["scan", "--target", str(y), "--only", "chaos", "--out", str(tmp_path / out),
                                       *flag])
        assert res.exit_code == 0, res.output
    (a,), (b,) = (tmp_path / "a").iterdir(), (tmp_path / "b").iterdir()
    assert (a / "resilience.json").exists() and not (b / "resilience.json").exists()
    assert not (b / "faults.jsonl").exists()
