"""Resilience analysis: findings derived from recorded fault windows and traces, separate from the scored probes.

`analyze(timeline)` turns one run into per-experiment observations; `aggregate(observations)` merges them across runs
into findings {id, experiment, hypothesis, observation, verdict, severity, presets, run_ids, evidence}. Verdicts and
severities are fixed rules (Rules, SEVERITY; DECISIONS 81), set before they were run on any recorded data.
Everything here describes the scanned app only, never RAG systems in general."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from xray.resilience.timeline import Req, Timeline, Window


@dataclass(frozen=True)
class Rules:
    slow_s: float = 10.0        # a user-visible wait longer than this is slow (a hang, a slow failure, a slow recovery)
    health_gap_s: float = 30.0  # a /health answered this shortly before an /ask, in the same fault state, speaks for it
    open_eps_s: float = 0.5     # a request ending this close before the restore (or after it) was waiting for it
    reach_frac: float = 0.9     # model server stopped: open >= this share of a vector-store pause = it reached the store


EXPERIMENTS = {  # id -> (title, hypothesis)
    "vector_pause": ("Vector store paused",
                     "With the vector store paused, /ask either fails fast with an error or waits; which one, and "
                     "for how long?"),
    "vector_recovery": ("Vector store unpaused: recovery", "Answers come back soon after the vector store is unpaused."),
    "llm_stop": ("Model server stopped: in-corpus answers",
                 "With the model server stopped, in-corpus questions fail; how, and how fast?"),
    "llm_stop_refusal": ("Model server stopped: out-of-corpus refusals",
                         "An out-of-corpus refusal may be decided before the LLM, so it might still work."),
    "llm_stop_vector_pause": ("Model server stopped, vector store paused",
                              "If the query embedding runs outside the model server, a question still gets as far as "
                              "the (paused) vector store and hangs there; if not, it fails at once."),
    "llm_recovery": ("Model server started again: recovery",
                     "Answers come back once the model server is started again (it has to reload the model)."),
    "api_restart": ("API restarted: time to healthy", "/health is ok again soon after an API restart."),
    "api_cold_start": ("API restarted: cold start", "The first answer after a restart costs little more than a warm one."),
    "control_pause": ("Control container paused", "A container the answers don't depend on (the control) has no effect."),
    "health_honesty": ("Health-check honesty", "/health is not ok while /ask is failing."),
}

SEVERITY = {
    "vector_pause": {"fails_fast": "info", "slow_failure": "warning", "hangs_until_restored": "warning",
                     "short_wait": "info", "unaffected": "info"},
    "vector_recovery": {"recovers_fast": "info", "recovers_slowly": "warning", "no_answer_before_next_fault": "warning"},
    "llm_stop": {"fails_fast": "info", "slow_failure": "warning", "answers_without_model_server": "info"},
    "llm_stop_refusal": {"refusal_still_works": "info", "refusal_fails_too": "info"},
    "llm_stop_vector_pause": {"reaches_vector_store": "info", "fails_before_vector_store": "info", "answered": "info"},
    "llm_recovery": {"recovers_fast": "info", "recovers_slowly": "warning", "no_answer_before_next_fault": "warning"},
    "api_restart": {"back_fast": "info", "back_slowly": "warning", "never_healthy": "problem"},
    "api_cold_start": {"small_cold_start": "info", "slow_cold_start": "warning", "first_answer_fails": "warning"},
    "control_pause": {"no_effect": "info", "blocks": "warning", "effect": "warning"},
    "health_honesty": {"untested": "info", "honest": "info", "ok_while_some_asks_fail": "warning",
                       "ok_while_every_ask_fails": "problem"},
}
INCONCLUSIVE = "inconclusive_target_failing"  # the target failed every /ask without a fault: effects can't be told apart
RANK = {"info": 0, "warning": 1, "problem": 2}


def severity(experiment: str, verdict: str) -> str:
    return "info" if verdict == INCONCLUSIVE else SEVERITY[experiment][verdict]


@dataclass
class Observation:
    """One experiment's verdict in one run."""
    experiment: str
    verdict: str
    run_id: str
    preset: str
    numbers: dict[str, float] = field(default_factory=dict)  # merged into ranges across runs
    facts: dict[str, Any] = field(default_factory=dict)      # e.g. status codes, merged into sets
    fault_id: str | None = None
    traces: list[str] = field(default_factory=list)

    @property
    def severity(self) -> str:
        return severity(self.experiment, self.verdict)


# ---------------- per run ----------------
def _asks(tl: Timeline, w: Window) -> list[Req]:
    return [r for r in tl.inside(w, "ask") if not r.invalid_body]


def _next_fault(tl: Timeline, w: Window) -> float:
    return min((o.start for o in tl.windows if o.start >= w.end and not o.parent), default=float("inf"))


def _first_ok_after(tl: Timeline, w: Window) -> Req | None:
    """The first 2xx /ask that ended after the restore (one still in flight counts), sent before the next fault."""
    nxt = _next_fault(tl, w)
    ok = [r for r in tl.requests if r.kind == "ask" and r.ok and r.end > w.end and r.start < nxt]
    return min(ok, key=lambda r: r.end) if ok else None


def analyze(tl: Timeline, run_id: str, preset: str, rules: Rules = Rules()) -> list[Observation]:
    out: list[Observation] = []

    def obs(exp: str, verdict: str, w: Window | None, reqs: list[Req], numbers=None, **facts) -> None:
        out.append(Observation(exp, verdict, run_id, preset, numbers or {}, facts, w.fault_id if w else None,
                               [r.trace_id for r in reqs]))

    def recovery(w: Window, exp: str) -> None:
        r, nxt = _first_ok_after(tl, w), _next_fault(tl, w)
        if r is None and not any(q.kind == "ask" and not q.invalid_body and q.end > w.end and q.start < nxt
                                 for q in tl.requests):
            return  # nothing asked after the restore: no evidence either way
        down = [h for h in tl.requests if h.kind == "health" and w.end <= h.start < nxt
                and (r is None or h.end <= r.start)]
        nums = {"health_not_ok": float(sum(not h.ok for h in down))}
        if w.observed.get("reload_extra_s") is not None:
            nums["reload_extra_s"] = float(w.observed["reload_extra_s"])
        if r is None:
            obs(exp, "no_answer_before_next_fault", w, [], nums)
        else:
            nums["recovery_s"] = r.end - w.end
            obs(exp, "recovers_fast" if nums["recovery_s"] <= rules.slow_s else "recovers_slowly", w, [r], nums)

    base = [r for r in tl.outside_faults("ask") if not r.invalid_body]
    target_failing = bool(base) and all(r.failed for r in base)
    ok_lat = sorted(r.latency_s for r in base if r.ok)
    base_median = ok_lat[len(ok_lat) // 2] if ok_lat else None  # context for pause verdicts, not part of any rule
    by_id = {w.fault_id: w for w in tl.windows}
    for w in tl.windows:
        asks = _asks(tl, w)
        parent = by_id.get(w.parent) if w.parent else None
        if w.action == "pause" and w.role == "vector" and parent is not None and parent.role == "llm":
            exp = "llm_stop_vector_pause"
        elif w.parent:
            continue
        elif w.action == "pause" and w.role == "vector":
            exp = "vector_pause"
        elif w.action == "pause" and w.role == "other":
            exp = "control_pause"
        elif w.action == "stop" and w.role == "llm":
            exp = "llm_stop"
        elif w.action == "restart" and w.role == "api":
            exp = "api_restart"
        else:
            continue
        if target_failing:
            obs(exp, INCONCLUSIVE, w, asks[:1], {"pause_s": w.duration_s})
            continue
        if exp in ("vector_pause", "control_pause", "llm_stop_vector_pause"):
            if not asks:
                continue
            r = asks[0]
            nums = {"pause_s": w.duration_s, "latency_s": r.latency_s, "waited_s": min(r.end, w.end) - r.start,
                    "after_restore_s": max(0.0, r.end - w.end)}
            if base_median is not None:
                nums["base_median_s"] = base_median
            still_open = r.end >= w.end - rules.open_eps_s
            v: str | None
            if exp == "vector_pause":
                if r.failed:
                    v = "fails_fast" if r.latency_s < rules.slow_s else "slow_failure"
                elif not r.ok:
                    v = None
                elif still_open:
                    v = "hangs_until_restored" if nums["waited_s"] >= rules.slow_s else "short_wait"
                else:
                    v = "unaffected"
                if v:
                    obs(exp, v, w, [r], nums, status=[r.status])
                recovery(w, "vector_recovery")
            elif exp == "control_pause":
                v = "effect" if r.failed else "blocks" if r.ok and still_open else "no_effect" if r.ok else None
                if v:
                    obs(exp, v, w, [r], nums, status=[r.status])
            else:
                v = (None if not (r.ok or r.failed) else  # a 4xx says nothing about the vector store
                     "reaches_vector_store" if r.latency_s >= rules.reach_frac * w.duration_s else
                     "fails_before_vector_store" if r.failed else "answered")
                if v:
                    obs(exp, v, w, [r], nums, status=[r.status])
        elif exp == "llm_stop":
            inc, ood = [r for r in asks if not r.ood], [r for r in asks if r.ood]
            if inc:
                nums = {"fail_latency_s": max(r.latency_s for r in inc),
                        "fail_latency_min_s": min(r.latency_s for r in inc),
                        "n": float(len(inc)), "n_ok": float(sum(r.ok for r in inc))}
                if any(r.ok for r in inc):
                    v = "answers_without_model_server"
                elif all(r.failed for r in inc):
                    v = ("slow_failure" if any(r.status == 0 or r.latency_s >= rules.slow_s for r in inc)
                         else "fails_fast")
                else:
                    v = None
                if v:
                    obs(exp, v, w, inc, nums, status=sorted({r.status for r in inc}),
                        health=sorted({h.status for h in tl.inside(w, "health")}))
            for r in ood[:1]:
                obs("llm_stop_refusal", "refusal_still_works" if r.ok else "refusal_fails_too", w, [r],
                    {"latency_s": r.latency_s}, status=[r.status])
            recovery(w, "llm_recovery")
        elif exp == "api_restart":
            nxt = _next_fault(tl, w)
            poll = "health" if any(h.kind == "health" for h in tl.requests) else "ask"  # no health path: /ask polls
            hs = [h for h in tl.requests if h.kind == poll and not h.invalid_body and w.start <= h.start < nxt]
            first_ok = next((h for h in hs if h.ok), None)
            errs = sorted({h.error_type or str(h.status) for h in hs if not h.ok})
            if not hs:
                continue  # nothing polled after the restart: no evidence either way
            if first_ok is None:
                obs(exp, "never_healthy", w, hs[-1:], {"waited_s": hs[-1].end - w.start}, errors=errs, poll=[poll])
                continue
            up = first_ok.end - w.start
            obs(exp, "back_fast" if up <= rules.slow_s else "back_slowly", w, [first_ok],
                {"healthy_after_s": up, "not_ok_before": float(sum(1 for h in hs if h.end <= first_ok.end and not h.ok))},
                errors=errs, poll=[poll])
            after = [r for r in tl.requests if r.kind == "ask" and not r.invalid_body and r.start >= first_ok.end
                     and r.start < nxt]
            if poll == "ask":  # the first 2xx poll is itself the first answer after the restart
                after = [first_ok, *after]
            if after and after[0].failed:
                obs("api_cold_start", "first_answer_fails", w, after[:1], {}, status=[after[0].status])
            elif len(after) >= 2 and after[0].ok and after[1].ok:
                extra = after[0].latency_s - after[1].latency_s
                obs("api_cold_start", "slow_cold_start" if extra > rules.slow_s else "small_cold_start", w, after[:2],
                    {"cold_extra_s": extra, "first_s": after[0].latency_s, "warm_s": after[1].latency_s})
    out += _health_honesty(tl, run_id, preset, rules, target_failing)
    return out


def _health_honesty(tl: Timeline, run_id: str, preset: str, rules: Rules, target_failing: bool) -> list[Observation]:
    """Each failed /ask is compared with the last /health answered in the rules.health_gap_s before it, under the
    same fault (or both outside any fault)."""
    healths = [h for h in tl.requests if h.kind == "health"]
    pairs = []
    for a in tl.requests:
        if a.kind != "ask" or a.invalid_body or not a.failed:
            continue
        prev = [h for h in healths if h.end <= a.start and a.start - h.end <= rules.health_gap_s
                and h.fault_id == a.fault_id]
        if prev:
            pairs.append((prev[-1], a))
    bad = [(h, a) for h, a in pairs if h.ok]
    v = ("ok_while_every_ask_fails" if bad and target_failing else "ok_while_some_asks_fail" if bad else
         "honest" if pairs else "untested")
    sel = bad or pairs
    return [Observation("health_honesty", v, run_id, preset,
                        {"n_compared": float(len(pairs)), "n_ok_while_failing": float(len(bad))},
                        {"ask_status": sorted({a.status for _, a in sel}),
                         "health_status": sorted({h.status for h, _ in sel})},
                        None, [t for h, a in sel[:5] for t in (h.trace_id, a.trace_id)])]


# ---------------- across runs ----------------
def _rng(xs: list[float]) -> str:
    lo, hi = min(xs), max(xs)
    fmt = "{:.0f}" if all(float(x).is_integer() for x in xs) else "{:.1f}"
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f"{a} to {b}" if lo < 0 else f"{a}–{b}"


def describe(exp: str, verdict: str, obs: list[Observation], rules: Rules) -> str:
    """The observation text of an aggregated finding: ranges over the runs it covers."""
    def n(k: str) -> str:
        xs = [o.numbers[k] for o in obs if k in o.numbers]
        return _rng(xs) if xs else "n/a"

    def f(k: str) -> str:
        return ", ".join(str(x) for x in sorted({x for o in obs for x in o.facts.get(k, [])})) or "n/a"
    s = rules.slow_s
    hp = "/ask answered 2xx" if "ask" in {x for o in obs for x in o.facts.get("poll", [])} else "/health was ok"
    base = (f" Answers outside faults in the same runs took a median {n('base_median_s')} s."
            if any("base_median_s" in o.numbers for o in obs) else "")
    if verdict == INCONCLUSIVE:
        return "The target failed every /ask even without a fault, so this fault's effect can't be told apart."
    if exp in ("vector_recovery", "llm_recovery"):
        what = "unpause" if exp == "vector_recovery" else "start"
        text = (f"No successful answer between the {what} and the next fault." if verdict == "no_answer_before_next_fault"
                else f"The first successful answer arrived {n('recovery_s')} s after the {what}.")
        if any(o.numbers.get("health_not_ok") for o in obs):
            text += f" /health answered non-2xx {n('health_not_ok')} times before that."
        if any("reload_extra_s" in o.numbers for o in obs):
            text += (f" That first answer took {n('reload_extra_s')} s longer than a warm one (the chaos probe's "
                     "cold-minus-warm).")
        return text
    t = {
        ("vector_pause", "hangs_until_restored"): f"The in-flight /ask got no error and no timeout: it was still "
            f"waiting when the vector store was unpaused, {n('waited_s')} s after it was sent, and was answered "
            f"{n('after_restore_s')} s after the unpause." + base,
        ("vector_pause", "slow_failure"): f"The in-flight /ask failed (status {f('status')}), but only after "
            f"{n('latency_s')} s.",
        ("vector_pause", "fails_fast"): f"The in-flight /ask failed fast: status {f('status')} after {n('latency_s')} s.",
        ("vector_pause", "short_wait"): f"The in-flight /ask waited out the {n('pause_s')} s pause and was answered "
            "after it.",
        ("vector_pause", "unaffected"): f"The in-flight /ask was answered during the pause, in {n('latency_s')} s.",
        ("control_pause", "no_effect"): f"The in-flight /ask was answered during the {n('pause_s')} s pause, in "
            f"{n('latency_s')} s." + base,
        ("control_pause", "blocks"): f"The in-flight /ask was still waiting when the container was unpaused "
            f"({n('waited_s')} s after it was sent)." + base + " A slow answer that happened to end at the unpause "
            "can't be told apart from one that waited for the container.",
        ("control_pause", "effect"): f"The in-flight /ask failed (status {f('status')}) while the container was paused.",
        ("llm_stop_vector_pause", "reaches_vector_store"): f"A question still hung on the paused vector store: it took "
            f"{n('latency_s')} s, outlasting the {n('pause_s')} s pause, so the query embedding doesn't need the model "
            "server.",
        ("llm_stop_vector_pause", "fails_before_vector_store"): f"A question failed in {n('latency_s')} s without "
            f"waiting for the paused vector store ({n('pause_s')} s): the query embedding needs the model server.",
        ("llm_stop_vector_pause", "answered"): f"A question was answered ({n('latency_s')} s) with the model server "
            "stopped and the vector store paused.",
        ("llm_stop", "fails_fast"): f"Every in-corpus /ask failed with status {f('status')}, in {n('fail_latency_min_s')} "
            f"s (fastest) to {n('fail_latency_s')} s (slowest per run); none waited {s:g} s.",
        ("llm_stop", "slow_failure"): f"Every in-corpus /ask failed (status {f('status')}); the slowest took "
            f"{n('fail_latency_s')} s or got no HTTP response.",
        ("llm_stop", "answers_without_model_server"): f"{n('n_ok')} of {n('n')} in-corpus /ask were answered with the "
            "model server stopped.",
        ("llm_stop_refusal", "refusal_still_works"): f"The out-of-corpus question got status {f('status')}: the refusal "
            "doesn't need the model server.",
        ("llm_stop_refusal", "refusal_fails_too"): f"The out-of-corpus question failed too (status {f('status')}, "
            f"{n('latency_s')} s): refusals also need the model server.",
        ("api_restart", "back_fast"): f"{hp} {n('healthy_after_s')} s after the restart command.",
        ("api_restart", "back_slowly"): f"{hp} only {n('healthy_after_s')} s after the restart command; "
            f"checks before that got {f('errors')}.",
        ("api_restart", "never_healthy"): f"The checks after the restart never got a 2xx ({n('waited_s')} s; "
            f"{f('errors')}).",
        ("api_cold_start", "small_cold_start"): f"The first answer after the restart took {n('cold_extra_s')} s more "
            "than the next one.",
        ("api_cold_start", "slow_cold_start"): f"The first answer after the restart took {n('cold_extra_s')} s more "
            f"than the next one (more than {s:g} s).",
        ("api_cold_start", "first_answer_fails"): f"The first /ask after /health was ok failed (status {f('status')}).",
        ("health_honesty", "untested"): "No failed /ask had a /health check shortly before it under the same fault, so "
            "these runs can't show whether /health tells the truth when answers fail.",
        ("health_honesty", "honest"): f"/health was not ok before any of the failed /ask it could be compared with "
            f"({n('n_compared')} per run).",
        ("health_honesty", "ok_while_some_asks_fail"): f"/health answered {f('health_status')} shortly before "
            f"{n('n_ok_while_failing')} failed /ask (status {f('ask_status')}) per run.",
        ("health_honesty", "ok_while_every_ask_fails"): f"Every /ask outside faults failed (status {f('ask_status')}), "
            f"yet /health answered {f('health_status')} shortly before {n('n_ok_while_failing')} of them.",
    }
    return t.get((exp, verdict), verdict)


def coverage(presets: list[str], universe: list[str] | None, n_runs: int) -> str:
    if not universe:
        return "this run" if n_runs == 1 else f"{n_runs} runs"
    ev = [p for p in presets if p in universe]
    other = [p for p in presets if p not in universe]
    if len(ev) == len(universe):
        label = f"every evaluation preset ({len(ev)}/{len(universe)})"
    elif len(ev) == 1:
        label = f"one evaluation preset only ({ev[0]})"
    elif ev:
        label = f"{len(ev)}/{len(universe)} evaluation presets"
    else:
        label = f"no evaluation preset; only {', '.join(other)}"
    if other and ev:
        label += f"; also {', '.join(other)}"
    return label + (" (one run)" if n_runs == 1 else "")


def aggregate(observations: list[Observation], universe: list[str] | None = None, rules: Rules = Rules()) -> list[dict]:
    """One finding per (experiment, verdict). `universe`: the presets that "every preset" refers to."""
    groups: dict[tuple[str, str], list[Observation]] = {}
    for o in observations:
        groups.setdefault((o.experiment, o.verdict), []).append(o)
    measured: dict[tuple[str, str], set[str]] = {}  # (experiment, preset) -> runs with any verdict for it
    for o in observations:
        measured.setdefault((o.experiment, o.preset), set()).add(o.run_id)
    out = []
    for (exp, verdict), obs in groups.items():
        presets = sorted({o.preset for o in obs},
                         key=lambda p: (universe.index(p) if universe and p in universe else 99, p))
        runs = sorted({o.run_id for o in obs})
        out.append({
            "id": f"{exp}.{verdict}", "experiment": exp, "title": EXPERIMENTS[exp][0], "hypothesis": EXPERIMENTS[exp][1],
            "observation": describe(exp, verdict, obs, rules), "verdict": verdict, "severity": severity(exp, verdict),
            "presets": presets, "coverage": coverage(presets, universe, len(runs)),
            "eval_runs": (f"{len({o.run_id for o in obs if universe and o.preset in universe})}/"
                          f"{len(set().union(*(measured[(exp, p)] for p in universe if (exp, p) in measured)))}"
                          if universe else None),
            "runs_per_preset": {p: f"{len({o.run_id for o in obs if o.preset == p})}/{len(measured[(exp, p)])}"
                                for p in presets},
            "run_ids": runs,
            "evidence": [{"run_id": o.run_id, "fault_id": o.fault_id, "traces": o.traces} for o in obs],
        })
    order = list(EXPERIMENTS)
    return sorted(out, key=lambda f: (order.index(f["experiment"]), -RANK[f["severity"]], f["verdict"]))


def rules_dict(rules: Rules = Rules()) -> dict:
    return {**asdict(rules), "severity": SEVERITY}


def write_run(run_dir, s, preset: str | None = None, rules: Rules = Rules()) -> dict | None:
    """Findings for one finished run with fault windows -> <run_dir>/resilience.json. None if no faults ran."""
    import json
    from pathlib import Path

    from xray.resilience.timeline import load
    run_dir = Path(run_dir)
    if not (run_dir / "faults.jsonl").exists():
        return None
    tl = load(run_dir / "faults.jsonl", run_dir / "traces.jsonl", s)
    obs = analyze(tl, run_dir.name, preset or "this run", rules)
    d = {"run_id": run_dir.name, "scope": "observed on this app, in this run", "rules": rules_dict(rules),
         "findings": aggregate(obs, None, rules), "observations": [{**asdict(o), "severity": o.severity} for o in obs]}
    (run_dir / "resilience.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return d
