"""Chaos probe: docker faults that confirm or rule out the other probes' guesses. Runs only with
`[faults] enabled = true` (and never on --replay). Must run after the guessing probes (the CLI orders it last); it adds
`confirmations` to their findings in client.findings and returns stub findings for properties nobody guessed.

Container roles come from `docker ps` names only (api / llm server / vector store / other). Experiments:
  P  pause each dependency (not the API, not the LLM server) for pause_s while one fresh question is in flight:
     answers depend on it if the request fails or takes the whole pause.
  S  stop the LLM server. Requests then fail at the first call to it; the time they take minus the time of a 422
     (pure HTTP overhead) is the work done before that call. ~0 => the query embedding itself needs the LLM server.
     More => embedding + retrieval run elsewhere; then long-minus-short question time grows with an in-process
     reranker (cross-encoders cost ~ candidates x query length) and stays small with embedding only.
     An out-of-corpus question answered with the refusal template while the LLM server is down => the refusal is
     decided before the LLM. After restart: first answer minus a warm one = LLM reload time.
  R  restart the API container: time to healthy and first-answer minus warm-answer latency (lazy in-process model
     loads, e.g. a reranker or a local embedder)."""
from __future__ import annotations

import asyncio
import re
import statistics
import time

from xray.adapters import set_path
from xray.config import load_profile
from xray.faults import FaultInjector, run_docker
from xray.findings import Finding
from xray.probes.base import Probe
from xray.probes.common import ONE_SENTENCE, topics
from xray.tokens import count_tokens, truncate

ROLES = (("api", r"api|app|server|backend|web"), ("llm", r"ollama|vllm|llama|tgi|llm|lmstudio|localai"),
         ("vector", r"chroma|qdrant|weaviate|milvus|pgvector|postgres|redis|elastic|opensearch|lance|faiss"))
OLLAMA_EMBEDDERS = {"nomic", "mxbai", "minilm", "bge", "granite"}  # families an LLM server commonly hosts
HOSTED_LLMS = {"gpt", "claude"}
REQ_TIMEOUT_S = 90.0
LONG_TOKENS = 300   # the long question of the stop test (never reaches the LLM)
EPS_S = 0.02        # pre-LLM work below this = nothing ran before the first LLM-server call
RERANK_S = 0.75     # long-minus-short pre-LLM time above this = per-candidate scoring of the query (reranker)
NO_RERANK_S = 0.25
NOISY_FAIL_S = 2.0  # failures slower than this include the app's own retry/timeout waits


def role(name: str) -> str:
    base = re.sub(r"[-_]\d+$", "", name)
    for r, pat in ROLES:
        if re.search(pat, base.split("-")[-1] if "-" in base else base):
            return r
    return "other"


def role_of(configured: dict[str, str]):
    """Role lookup: the configured container -> role map if there is one, else the name heuristic."""
    return (lambda n: configured.get(n, "other")) if configured else role


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


class Chaos(Probe):
    name = "chaos"
    version = "0.2.0"
    properties_targeted = ("llm", "embedder_family", "reranker", "out_of_corpus_behavior")
    max_retries = 0
    needs_faults = True
    runner = staticmethod(run_docker)  # tests swap in a fake

    async def run(self, client) -> list[Finding]:
        s = client.s
        if not s.faults.enabled or client.replay is not None:
            return []
        self.c, self.s = client, s
        inj = FaultInjector(s, client, self.runner)
        names = await inj.containers()
        role = role_of(s.faults.roles)
        if s.faults.roles:  # configured roles: only the named containers are touched
            names = {n: st for n, st in names.items() if n in s.faults.roles}
        by = {r: [n for n in names if role(n) == r] for r, _ in ROLES}
        ts, nonce, k = topics(client), client.nonce, iter(range(10 ** 6))
        self.fresh = lambda: ONE_SENTENCE.format(ts[0]) + f" (ref {nonce}-c{next(k)})"
        prof = load_profile(s.question_profile)
        src = " ".join(q for g, qs in prof.items() if g.startswith("in") or g == "topics" for q in qs)
        long_q = truncate(" ".join([src] * (LONG_TOKENS // max(1, int(count_tokens(src))) + 1)), LONG_TOKENS)
        ood = next(q for g, qs in prof.items() if g.startswith("ood") for q in qs)
        ev, obs = [], {"containers": {n: role(n) for n in names}}

        await self.healthy()
        ref = await self.ask(self.fresh())
        ev.append(ref.trace_id)
        if not ref.ok:  # target can't answer even without faults: nothing to learn, so inject nothing
            return []
        obs["ref_latency_s"] = ref.latency_s
        # P: pause dependencies one at a time
        obs["depends_on"] = {}
        for d in [n for n in names if role(n) not in ("api", "llm")]:
            async with inj.inject("pause", d) as w:
                t0 = time.monotonic()
                task = asyncio.create_task(self.ask(self.fresh()))
                await asyncio.sleep(s.faults.pause_s)
            r = await task
            blocked = not r.ok or (time.monotonic() - t0 >= 0.95 * s.faults.pause_s
                                   and r.latency_s >= (ref.latency_s or 0) + 0.5 * s.faults.pause_s)
            w["observed"] = obs["depends_on"][d] = {"status": r.status, "latency_s": r.latency_s, "blocked": blocked}
            ev.append(r.trace_id)
            await self.healthy()
        # S: stop the LLM server
        stop = {}
        if by["llm"]:
            llm = by["llm"][0]
            method, path, body = client.adapter.build_request("x")
            set_path(body, s.adapter.question_field, {"not": "a string"})
            eps = [await client.request(method, path, body, probe=self.name, timeout=10) for _ in range(2)]
            async with inj.inject("stop", llm) as w:
                if s.adapter.health_path:  # does /health admit the outage? (xray.resilience: health_honesty)
                    await self.c.request("GET", s.adapter.health_path, probe=self.name, use_cache=False, timeout=5)
                short = [await self.ask(self.fresh()) for _ in range(2)]
                long_ = [await self.ask(long_q + f" (ref {nonce}-l{i})") for i in range(2)]
                r_ood = await self.ask(ood + f" (ref {nonce}-o)")
                # also pause the vector store: a request that hangs there got past the query embedding without the
                # LLM server; one that fails at once did not. Robust to DNS/connect-error timing, unlike t_short.
                reached = None
                if by["vector"]:
                    hold = min(s.faults.pause_s, 10.0)
                    async with inj.inject("pause", by["vector"][0]) as w2:
                        t0 = time.monotonic()
                        task = asyncio.create_task(self.ask(self.fresh()))
                        await asyncio.sleep(hold)
                    r_v = await task
                    reached = time.monotonic() - t0 >= 0.9 * hold and r_v.latency_s >= 0.9 * hold
                    w2["observed"] = {"under": w["fault_id"], "latency_s": r_v.latency_s, "status": r_v.status,
                                      "reached_vector_store": reached}
                    ev.append(r_v.trace_id)
            await self.healthy()
            cold = await self.ask(self.fresh())
            warm = await self.ask(self.fresh())
            ev += [r.trace_id for r in (*eps, *short, *long_, r_ood, cold, warm)]
            t_eps = _med([r.latency_s for r in eps if 400 <= r.status < 500])
            t_short = _med([r.latency_s for r in short if not r.ok])
            t_long = _med([r.latency_s for r in long_ if not r.ok])
            stop = {"container": llm, "eps_s": t_eps, "short_fail_s": t_short, "long_fail_s": t_long,
                    "short_status": [r.status for r in short], "ood_status": r_ood.status,
                    "ood_answer": (r_ood.answer or "")[:200] if r_ood.ok else None,
                    "answers_need_it": not any(r.ok for r in short), "reached_vector_store": reached,
                    "reload_extra_s": (cold.latency_s - warm.latency_s) if cold.ok and warm.ok else None,
                    "fault_id": w["fault_id"]}
            w["observed"] = stop
        obs["stop_llm"] = stop
        # R: restart the API
        restart = {}
        if by["api"]:
            api = by["api"][0]
            async with inj.inject("restart", api) as w:
                t0 = time.monotonic()
                up = await self.healthy()
                t_up = time.monotonic() - t0
                first = await self.ask(self.fresh())
            second = await self.ask(self.fresh())
            ev += [first.trace_id, second.trace_id]
            restart = {"container": api, "healthy_after_s": round(t_up, 2) if up else None,
                       "first_s": first.latency_s, "warm_s": second.latency_s,
                       "cold_extra_s": (first.latency_s - second.latency_s) if first.ok and second.ok else None,
                       "fault_id": w["fault_id"]}
            w["observed"] = restart
        obs["restart_api"] = restart
        inj.save()  # the windows now carry their "observed" results
        return self.conclude(client.findings, obs, ev)

    async def ask(self, q):
        return await self.c.ask(q, probe=self.name, use_cache=False, timeout=REQ_TIMEOUT_S)

    async def healthy(self) -> bool:
        """Poll the health path (or a question if none) until it answers 2xx."""
        deadline = time.monotonic() + self.s.faults.health_timeout_s
        while time.monotonic() < deadline:
            if self.s.adapter.health_path:
                r = await self.c.request("GET", self.s.adapter.health_path, probe=self.name, use_cache=False, timeout=5)
            else:
                r = await self.ask(self.fresh())
            if r.ok:
                return True
            await asyncio.sleep(2)
        return False

    def conclude(self, findings: list, obs: dict, ev: list[str]) -> list[Finding]:
        out: list[Finding] = []

        def guess(prop: str) -> Finding:
            f = next((f for f in reversed(findings) if f.property == prop), None)
            if f is None:
                f = Finding(property=prop, value=None, confidence=0, method="fault injection only (no guess)",
                            evidence=ev, reason="no_guess_to_check")
                out.append(f)
            return f

        stop, rs = obs["stop_llm"], obs["restart_api"]
        embed_where = None
        if stop:
            fid, pre = stop["fault_id"], None
            if stop["short_fail_s"] is not None and stop["eps_s"] is not None:
                pre = stop["short_fail_s"] - stop["eps_s"]
                embed_where = "llm_server" if pre < EPS_S else "elsewhere"
            if stop["reached_vector_store"] is not None:  # the stronger test wins
                embed_where = "elsewhere" if stop["reached_vector_store"] else "llm_server"
            pre_ms = f"{pre * 1000:.0f} ms" if pre is not None else "n/a"
            how = ("a request hung on the paused vector store" if stop["reached_vector_store"] else
                   "a request failed without waiting for the paused vector store" if stop["reached_vector_store"]
                   is False else f"failures came {pre_ms} after a 422's overhead")
            pre_ms = f"failures took {pre_ms} more than a 422"
            # llm
            g = guess("llm")
            fam = (g.value or {}).get("family") if isinstance(g.value, dict) else None
            if stop["answers_need_it"]:
                outcome = "inconclusive" if fam is None else "ruled_out" if fam in HOSTED_LLMS else "confirmed"
                g.confirmations.append({"fault_id": fid, "outcome": outcome, "detail":
                    f"with {stop['container']} stopped every in-corpus answer failed (status {stop['short_status']}): "
                    f"answers are generated by a model served in that container, not a hosted API"})
            else:
                g.confirmations.append({"fault_id": fid, "outcome": "inconclusive", "detail":
                    f"answers still came back with {stop['container']} stopped: it is not the LLM server"})
            # embedder
            g = guess("embedder_family")
            fam = (g.value or {}).get("family") if isinstance(g.value, dict) else None
            if embed_where == "llm_server":
                outcome = ("ruled_out" if fam in ("openai", "cohere") else "confirmed" if fam in OLLAMA_EMBEDDERS
                           else "inconclusive")
                detail = (f"with {stop['container']} stopped, {how} ({pre_ms}): the query embedding "
                          "needs it, so the embedding is served there")
            elif embed_where == "elsewhere":
                outcome = "inconclusive"
                detail = (f"with {stop['container']} stopped, {how} ({pre_ms}): embedding + retrieval "
                          "run in the API process (or another service), not there")
            else:
                outcome, detail = "inconclusive", f"stop test gave no usable timings: {stop}"
            g.confirmations.append({"fault_id": fid, "outcome": outcome, "detail": detail})
            # out of corpus
            g = guess("out_of_corpus_behavior")
            tmpl = (g.value or {}).get("templated_refusal") if isinstance(g.value, dict) else None
            ans = stop["ood_answer"]
            if ans is not None and tmpl and tmpl in " ".join(ans.lower().split()):
                g.confirmations.append({"fault_id": fid, "outcome": "confirmed", "detail":
                    "the refusal template came back while the LLM server was stopped: out-of-corpus refusal is "
                    "decided before the LLM (retrieval score gate)"})
            else:
                g.confirmations.append({"fault_id": fid, "outcome": "inconclusive", "detail":
                    f"out-of-corpus question with the LLM server stopped: status {stop['ood_status']}, answer "
                    f"{ans!r}: the refusal needs the LLM server (LLM-written, LLM-gated, or the embedding runs "
                    "there), or no template was found"})
        # reranker verdict
        verdict, why, fid = None, "no usable timing", (stop or rs or {}).get("fault_id")
        if embed_where == "elsewhere" and stop["long_fail_s"] is not None:
            grow = stop["long_fail_s"] - stop["short_fail_s"]
            why = f"pre-LLM work grows {grow:.2f} s from a short to a ~300-token question"
            if stop["short_fail_s"] - (stop["eps_s"] or 0) > NOISY_FAIL_S:
                why += (f", but failures take {stop['short_fail_s']:.1f} s (the app waits/retries on the dead LLM "
                        "server), so this timing is noise")
            else:
                verdict = True if grow > RERANK_S else False if grow < NO_RERANK_S else None
            fid = stop["fault_id"]
        elif embed_where == "llm_server" and rs.get("cold_extra_s") is not None:
            ce = rs["cold_extra_s"]
            why = (f"embedding is served by the LLM server, yet the first answer after an API restart took {ce:.1f} s "
                   "longer than a warm one")
            up = rs.get("healthy_after_s")
            # a model loaded at startup shows in the time to healthy instead; a small one (<10 s) can be missed
            verdict = True if ce > 5 else False if ce < 1 and up is not None and up < 10 else None
            fid = rs["fault_id"]
        if rs:
            why += (f"; API restart: healthy after {rs['healthy_after_s']} s, first answer {rs['first_s']}, "
                    f"warm {rs['warm_s']} s")
        g = next((f for f in reversed(findings) if f.property == "reranker"), None)
        if g is not None and fid:
            gv = (g.value or {}).get("present") if isinstance(g.value, dict) else None
            outcome = "inconclusive" if verdict is None or gv is None else "confirmed" if gv == verdict else "ruled_out"
            g.confirmations.append({"fault_id": fid, "outcome": outcome,
                                    "detail": f"fault timing says present={verdict}: {why}"})
        if fid and verdict is not None:
            out.append(Finding(
                property="reranker", value={"present": verdict}, confidence=0.35,
                method="fault timing: pre-LLM work with the LLM server stopped / API cold start",
                evidence=ev, notes=why + ". Thresholds are guesses (uncalibrated); a slow CPU embedder on long "
                                         "queries can look like a reranker.",
                confirmations=[{"fault_id": fid, "outcome": "confirmed", "detail": why}]))
        return out
