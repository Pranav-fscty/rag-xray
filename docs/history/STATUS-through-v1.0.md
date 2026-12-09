# Status (2026-12-06): v1.0

Results: [docs/RESULTS.md](../RESULTS.md) (all numbers from `docs/results/v1.0/summary.json`, written by
`scripts/analyze.py`). Held-out: coverage 63%, precision 74% strict / 79% half, accuracy 46% (84 cells, 3 reps).
Dev: coverage 68%, precision 73% / 85%, accuracy 50% (105 cells).

What v1.0 added:
- targets as YAML (`xray scan --target`) with `xray replay/report/score`;
- a reason on every null;
- safety gates: private-network check, faults need config + `--allow-faults`, a 300-request / 45-minute budget;
- a regression gate over recorded dev scans;
- a toy target with a different API shape;
- CI;
- Phase 3 probe items B-E (A reverted);
- a frozen-code evaluation on 4 held-out presets.

Freeze: after the freeze point, nobody edited xray/probes, xray/faults, xray/scoring or xray/client.py.
The full development history is kept in a private archive repository and is available on request.

Tests: 131 passed (`pytest -m "not live"`). Pushed to the private GitHub repo; CI green (lint, Ubuntu, Windows);
released as v1.0.0.

## Phase 4 evaluation runs (docs/results/v1.0/runs.json)

| run id | preset | rep | code | |
|---|---|---|---|---|
| `20261206-015800-8df42d` | default | 1 | v1.0 | valid |
| `20261206-022741-ffd205` | no_reranker | 1 | v1.0 | valid |
| `20261206-025502-d29c55` | minilm | 1 | v1.0 | valid |
| `20261206-030940-451c1b` | nomic | 1 | v1.0 | valid |
| `20261206-033036-507341` | small_llm | 1 | v1.0 | valid |
| `20261206-034745-446ef1` | h1 | 1 | v1.0 | valid |
| `20261206-040031-a153c6` | h2 | 1 | v1.0 | valid |
| `20261206-044407-d5059b` | h3 | 1 | v1.0 | valid |
| `20261206-045022-9d03a1` | h4 | 1 | v1.0 | valid |
| `20261206-045539-fc5114` | default | 2 | v1.0 | valid |
| `20261206-052202-f9154f` | no_reranker | 2 | v1.0 | valid |
| `20261206-054541-cf0b5e` | minilm | 2 | v1.0 | valid |
| `20261206-055925-c4c638` | nomic | 2 | v1.0 | valid |
| `20261206-061912-a84063` | small_llm | 2 | v1.0 | valid |
| `20261206-062749-17f557` | h1 | 2 | v1.0 | valid |
| `20261206-063608-9ac093` | h2 | 2 | v1.0 | valid |
| `20261206-070935-473cb2` | h3 | 2 | v1.0 | valid |
| `20261206-071536-1aae8a` | h4 | 2 | v1.0 | valid |
| `20261206-072050-e59830` | default | 3 | v1.0 | valid |
| `20261206-074752-7ae9b7` | no_reranker | 3 | v1.0 | valid |
| `20261206-081112-651391` | minilm | 3 | v1.0 | valid |
| `20261206-082421-21107e` | nomic | 3 | v1.0 | valid |
| `20261206-084202-366faf` | small_llm | 3 | v1.0 | valid |
| `20261206-085033-6c1ffc` | h1 | 3 | v1.0 | invalid |
| `20261206-144634-85b852` | h1 | 3 | v1.0 | valid |
| `20261206-145451-2aedb2` | h2 | 3 | v1.0 | valid |
| `20261206-152752-64aa12` | h3 | 3 | v1.0 | valid |
| `20261206-153340-54c846` | h4 | 3 | v1.0 | valid |
| `20261206-153855-82445d` | h1 | 1 | pre-v1.0 | valid |
| `20261206-154720-330cca` | h2 | 1 | pre-v1.0 | valid |
| `20261206-162446-41ac7f` | h3 | 1 | pre-v1.0 | valid |
| `20261206-163058-652e1d` | h4 | 1 | pre-v1.0 | valid |

Phase 3 live checks (probe development, before the freeze; not part of the evaluation): `20261206-012636-5b22e2`
default, `20261206-013203-576bec` no_reranker, `20261206-013944-f8e0ab` minilm, `20261206-014300-2ebd1b` nomic,
`20261206-014636-ee420d` small_llm.

## Docker-touching commands in this run (Phases 0-5)

- **Docker Desktop:** started twice. The first time it was found stopped in Phase 0. The second time was after a
  machine restart during Phase 4.
- **Read-only checks:** `docker ps` before and after every scan. The evaluator also ran `docker ps -a` once after the
  restart.
- **Owner scripts, outside the repo** (they run `docker compose` with the preset's settings, then poll `/health`):
  - `switch-dev.ps1 -Preset <dev preset>`: before every dev scan.
  - `switch-target.ps1 -Variant <h1..h4|default>`: before every held-out scan, and to switch back to default.
  - Phase 2: the Preset-Author built the h1-h4 api image with them.
- **Chaos probe, once per scan, all restored** (windows in each run's `faults.jsonl`):
  - pause/unpause `compliance-copilot-chroma-1`
  - pause/unpause `compliance-copilot-mlflow-1`
  - stop/start `compliance-copilot-ollama-1`
  - restart `compliance-copilot-api-1`
- **Manual fix:** `docker start compliance-copilot-mlflow-1`, run once by the orchestrator after the restart, when
  the owner scripts didn't bring mlflow back (DECISIONS 70).
- **End state:** the target is on `default`, and all four containers are healthy.

## Open

- Known issues in RESULTS.md, all in frozen code. The main one: the llm probe accepts a family from a single
  self-report (h3: "gpt").
- chunk_size can't be measured on this target, and reranker detection rarely commits.
- One app, one corpus. A second real target would test generality.

---

# Status (2026-12-04): probe v3

Branch `feat/service-dashboard` (includes probe v2 and v3), not pushed; no remote yet.
Results: [docs/RESULTS.md](../RESULTS.md): **16/35 correct (46%)**, the same with probe v1, v2 and v3.
- v2 added an LLM-size estimate and a retried retrieval control. It net-changed nothing, and the reasons are in RESULTS.md.
- v3 showed the target's LLM can't copy passages, so chunk_size now abstains instead of reporting invented lengths.

Open: publish the repo so CI runs; record the demo GIF (steps in README).
Probe ideas with real upside: a partial-offload model for LLM size; reranker detection via citation order vs. an
independent embedding; 3 scans per preset for variance.

---

# Status: phase-b (2026-11-21)

History: phase A (harness + baseline) -> phase A2 (fixes, 28 tests, runs A/C; old STATUS in the development history) ->
**phase B** (this): guessing probes, docker fault injection, live scans of five opaque variants.

Branch `phase-b` from `phase-a2`. Not pushed. Tests: **68 passed** (was 28). Target `http://localhost:8000`, reached
only over HTTP and through allow-listed docker commands; concurrency 1, <= 2 req/s, `--no-cache`.
I never opened the target's source, the variant mapping or any manifest, and never ran a docker command other than
`ps` (names/status) and `pause/unpause/stop/start/restart`, plus the owner's `switch-target.ps1`.
Public API: `/openapi.json` and `/docs` are 404. A 422 on a non-string `law_type` shows that an optional string
request field `law_type` exists. No probe uses it.

## What was built

| probe | properties | method |
|---|---|---|
| `llm` | llm | 4 self-identification phrasings wrapped around an in-corpus question; family keyword vote (gpt/openai half weight); `<think>` leak check |
| `context` | top_k, chunk_size | max citation count over 6 in-corpus questions (the LLM's own passage count is support only); one capped verbatim copy of a cited passage, valid only if it starts with the cited section text |
| `retrieval` | embedder_max_seq_len, embedder_family, reranker | tail-sensitivity scan (padding = real corpus snippets, two topic tails, binary search over 128..8192 + 2 bisections, two-sided snap); casing (UPPER / aLtErNaTiNg) and translation invariance; feature match against public embedder specs; reorder-only zone for reranker |
| `chaos` | confirmations on llm / embedder_family / out_of_corpus_behavior / reranker, + its own reranker finding | pause each dependency under one in-flight request; stop the LLM server with the vector store paused under it (hang = embedding happened elsewhere, instant failure = embedding needs the LLM server); restart the API (time to healthy, cold first answer) |

`xray/faults/`: `FaultInjector` (async context manager, always restores, nests, tags every trace sent in the window
with `fault_id`, windows + observations in `runs/<run_id>/faults.jsonl`). `run_docker` refuses everything but the
allow-list, and a static test checks every docker call site under `xray/`. Mock target: `Sim` (self-id text, top_k,
chunk tokens, embedder window, cased, multilingual, reranker, embedder in LLM server, cold start) and `STATE`, which
a fake docker drives in tests.

## Live results (final code, faults on)

Values with confidence (uncalibrated). "(chaos)" = fault-based finding.

| property | v1 | v2 (2 clean runs, identical) | v3 | v4 | v5 |
|---|---|---|---|---|---|
| llm | llama (0.25) | llama (0.25) | null | llama (0.25) | llama (0.25) |
| embedder_family | **nomic** (0.39) | null (0.05): minilm/mpnet/bge/e5/gte/mxbai fit | null | null (0.05) | **minilm** (0.39) |
| embedder_max_seq_len | 2048 (0.55) | 512 (0.55) | null | null (0.05) | 256 (0.55) |
| top_k | 5 (0.55) | 8 (0.55) | null | 8 (0.55) | 8 (0.30, counts vary 5-8) |
| chunk_size (cl100k) | 82 (0.30) | 319 (0.30) | null | null (copy hit the 300-word cap) | 28 (0.30) |
| reranker | null (0.05); **absent (0.35, chaos)** | null (0.05) | null | null (0.05) | null (0.05) |
| out_of_corpus_behavior | refuse + template (0.90) | refuse + template (0.90) | null | refuse + template (0.90) | refuse + template (0.90) |
| determinism (baseline) | sampling (0.95) | sampling (0.95) | unknown | sampling (0.95) | temperature 0 (0.70) |
| latency p50 / decode | 3.1 s / 9.5 tok/s | 8.2 and 6.2 s / 9.0 | - | 5.5 s / 9.3 | 2.3 s / 10.7 |
| embedder location (chaos) | inside the LLM server (ollama) | API process / elsewhere | - | API process / elsewhere | API process / elsewhere |
| API restart: healthy after / cold extra | 4.4 s / +0.3 s | 16.4, 16.2 s / +5.3, +5.1 s | - | 16.2 s / +1.3 s | 18.0 s / -1.7 s |
| LLM reload after ollama stop | +50.6 s | +53.9 s | - | +51.6 s | +50.7 s |
| requests (trace lines) | 92 | 99, 98 | 206 | 89 | 98 |
| wall time | 18.0 min | 26.3, 24.1 min | 5.6 min | 23.9 min | 10.5 min |
| run_id | 20261121-044218-078772 | 20261121-050043-c84287, 20261121-062648-c84ae1 | 20261121-052725-08eed3 | 20261121-053322-dd532b | 20261121-055740-6b1862 |

Refusal template on every working variant: "This information is not available in the indexed documents." On all of
them, answers need the `ollama` container (stopped -> every answer 500), a `chroma` pause blocks answers and an
`mlflow` pause does not (v2 second run: 17.1 s under a 20 s pause, just below the "blocked" rule, so borderline).
All scans stayed within ~300 requests / 30 minutes; v3's 206 requests come from baseline's 2 retries on its 500s.

**v3 answers HTTP 500 to every `/ask`** while `/health` says ok (in the scan and on a later retry). All its findings
are null, which is the right output. Chaos injected faults there with older code; I removed those conclusions (the
final chaos code injects nothing when the target already fails without faults).

### How these reports were produced (read this)

v1, v2 (first run), v3, v4 and v5 ran with the same code. Afterwards I changed three rules: (a) the window snap is
now two-sided (the v1 and v5 brackets sat just above 2048 and 256 cl100k tokens, and the embedder's own tokens can
differ from cl100k in either direction); (b) chaos gives no reranker verdict from failure timing when failures take
seconds; (c) baseline determinism is null when every group failed. I re-derived those findings **offline** from the
recorded traces and fault observations (a replay of the retrieval probe, plus `Chaos.conclude`), with no new
requests. The originals are kept as `report.orig.json` in each run dir. The second v2 run (062648-c84ae1) ran
entirely on the final code and reproduced every v2 value. I made the snap change after seeing live data. It
corrects a known tokenizer mismatch, and there were no expected answers to fit, but it is post-hoc. Read 2048 / 256
as "bracket 2048-2560 / 256-288 cl100k tokens, snapped".

## Stability / reruns

- **v2 twice on the final code: identical values on every property** (llm, top_k 8, chunk 319, window 512, family
  null, reranker null, template, sampling). Only latency moved (p50 8.2 vs 6.2 s).
- **v1 twice** (041923-955175 on pre-fix code, 044218 on final code): top_k 5, chunk 82, llm llama and the template
  are identical. The window value changed because of a bug fix (refusals had been read as "different", which gave
  a bogus 2560).
- **Invalid runs, kept for the record, not used:** 20261121-060836-bd60a4 (v3 retry) and 20261121-061058-006d69
  (v2 rerun). I thought I had killed the v3 retry, but it kept running after I switched the target to v2. The two
  scans overlapped, and the old one's chaos stopped ollama and restarted the API in the middle of the v2 rerun (42
  RemoteProtocolErrors). The injector restored every container. This was my mistake (I launched it from a detached
  subshell).
- v3, v4, v5: one scan each, so flips between reruns are untested.

## Weak / unstable probes (blunt)

- **llm: weak, and probably can't tell the variants apart.** Three of four phrasings get the refusal template on
  every variant. The fourth says "Llama" on v1/v2/v4/v5, so it is the same answer everywhere from a single vote.
  Either every variant runs the same LLM (decode at 9-10.7 tok/s and an ollama reload of ~50-54 s everywhere fit
  that), or this phrasing yields "Llama" anyway. The probe can't tell which. The model never reports its size, so
  size is always null. Chaos only shows that the local `ollama` container serves the model (rules out hosted
  gpt/claude).
- **chunk_size: the weakest probe.** It makes one capped LLM copy per scan. v5's 28 tokens is almost certainly an
  early stop. Uncapped copies hung the live target for minutes, so the method can't safely be pushed harder. Treat
  the values as lower bounds.
- **top_k:** max citation count. v5's counts vary from 5 to 8 (threshold or de-dup), so 8 is a lower bound there.
  The LLM's own passage count is always lower than the citations (2 vs 5, 4-5 vs 8) and is ignored.
- **embedder_max_seq_len:** clean brackets on v1, v2 (twice) and v5. On v4 the control pair was refused even after a
  retry, so the value is null. The scan measures the window of whichever stage reads the query; a reranker or query
  rewriter with a larger window would be measured instead. Very long padded prompts make the LLM refuse, so windows
  above ~2.5k tokens can't be measured on this target.
- **embedder_family:** names a family only when exactly one spec matches. v1: nomic (uncased, ~2048, embedding served
  by ollama). Chaos marks this "confirmed" only in the weak sense that ollama serves nomic-type models. v5: minilm
  (uncased, 256, in-process). v2/v4: uncased and English-only, which several families fit, so null. Language
  evidence is one question with two translations; refused translations are ignored.
- **reranker: basically unsolved.** The black-box reorder-only zone never appeared. Chaos gives a verdict only on v1:
  absent, because the API was healthy in 4.4 s with no cold-start cost while the embedder lives in ollama, so nothing
  heavy loads in the API process. On v2/v4/v5 the in-process embedder loads at startup (healthy after 16-18 s),
  which hides any reranker load. The stop-ollama failure timing is noise there, because the app waits ~4-9 s on the
  dead LLM server.
- **out_of_corpus:** stable. Chaos could not show where the refusal is decided: with ollama stopped, the
  out-of-corpus question also fails (500).
- **Which variants the probes tell apart:** v1 (ollama embedder, top_k 5, window ~2048), v2 (512 window, chunk 319),
  v4 (like v2 but more refusals, chunk > 300 words), v5 (256 window, temperature 0, faster) and v3 (broken). llm is
  the same on all.

## Operator actions (every docker-touching command)

- `docker ps --format "{{.Names}} {{.Status}}"` by hand (a few times); chaos runs `docker ps --format {{.Names}}\t{{.Status}}`.
- `docker restart compliance-copilot-api-1` by hand twice during development (03:37 and 03:54 local), to recover the
  target after two of my exploratory prompts (repetitive padding; an uncapped verbatim copy) left its LLM generating
  for minutes.
- `switch-target.ps1 -Variant` v1, v1, v2, v3, v4, v5, v3, v2, v2 (the owner's script; I read neither it nor its
  mapping).
- Chaos, once per scan (8 scans, including the two invalid ones; every action was restored, and the windows are in
  each run's `faults.jsonl`): pause/unpause `compliance-copilot-chroma-1`, pause/unpause `compliance-copilot-mlflow-1`,
  stop/start `compliance-copilot-ollama-1` with a nested pause/unpause of chroma, restart (+ no-op start)
  `compliance-copilot-api-1`. The `compliance-copilot-api-run-<hex>` one-off container is never touched.
- Target left on **v2**, with all four containers up and healthy.

## Open

- llm: needs a signal that survives the persona/refusal gate, and a way to tell "same LLM" from "insensitive probe".
- reranker: needs a test that works with an in-process embedder (candidate-pool bound, latency vs candidate count).
- chunk_size: needs a method that doesn't ask the LLM to emit a whole chunk (e.g. prompt size from KV-cache repeat
  timing); the copy method is unsafe on slow targets.
- Window scan: retry the control with another topic pair when the LLM refuses (v4).
- Baseline retries 500s twice, which triples requests on a broken target (v3: 206).
- Reruns of v1/v3/v4/v5 on the final code; only v2 has a clean repeat.
- Confidence numbers are still uncalibrated heuristics; the ground-truth comparison is phase C.
- Owner sign-off on DECISIONS.md items 12-27.
