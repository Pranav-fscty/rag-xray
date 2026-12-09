# Getting started

Overview: [README](../README.md). Everything here runs on a laptop; only the chaos part needs docker.

## 1. RAG basics, and what X-Ray looks at

A RAG (retrieval-augmented generation) service answers a question in steps:
1. An **embedder** turns the question into a vector. Embedders have an input limit, in tokens.
2. A **vector store** returns the stored document chunks closest to it. The documents were split into chunks of
   some size when they were indexed.
3. An optional **reranker** reorders those chunks, and the best **top_k** go into the prompt.
4. An **LLM** writes the answer from the prompt. It is often served by a separate model server, such as Ollama.
5. An **API** wraps all of it. It may refuse questions the documents don't cover.

Usually each part is its own container: the API, the vector store and the model server. X-Ray sees two things.
First, the API's HTTP answers (and citations, if the API returns them), from which it infers the parts listed above.
Second, what happens to those answers when it pauses, stops or restarts one container, from which it learns how
the pipeline behaves when a part breaks.

## 2. Install

Python 3.11 or newer (CI runs 3.11 on Ubuntu and Windows).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.lock        # Windows: .venv\Scripts\pip
.venv/bin/pip install -e . --no-deps              # the `xray` command
```

`requirements.lock` pins the whole dependency tree; `pyproject.toml` pins the direct dependencies.

## 3. Scan the toy target (2 minutes, no GPU, no docker)

`examples/toy_target/` is a tiny RAG service with its own API shape (`POST /v1/query`, answer at `$.data.reply`, no
citations) over a few public-domain paragraphs, with a stub "LLM".

```bash
python examples/toy_target/app.py &                              # http://127.0.0.1:8100
xray scan --target examples/toy_target/target.yaml --out runs    # ~40 requests, ~20 s
xray report runs/<run_id>                                        # self-contained runs/<run_id>/report.html
xray replay runs/<run_id>                                        # same probes on the recorded replies, no network
```

What to expect: the refusal template and determinism are found. Every citation-based property (top_k, chunk size,
embedder, reranker) comes back `null` with `reason: target_returns_no_citations`, and the LLM is `null` with
`no_self_report;size_b:no_hardware_info`. That is the abstain policy at work: no input, no guess.

![Toy-target scan (real output timing; scripts/record_demo.py)](img/demo.gif)

## 4. Reading a report

`xray report runs/<run_id>` writes `runs/<run_id>/report.html`. It is one file with no scripts, so it opens
anywhere. `xray show runs/<run_id>` prints the same findings in the terminal. Each **finding** (from
`report.json`) has these fields:
- `property` and `value`: the guess, e.g. `top_k` = 5. If `value` is `null`, `reason` says why X-Ray abstained,
  e.g. `target_returns_no_citations`. An abstention is a result, not a failure.
- `confidence`: a heuristic score between 0 and 1. It is **not** a calibrated probability.
- `evidence`: the trace ids it rests on. In the HTML report, each one expands to the raw request and response.
- `confirmations`: what a fault showed about the guess (`confirmed`, `ruled_out` or `inconclusive`), with the
  fault id.
- `supporting`: other probes' answers for the same property.

If the run had faults, the report also has a **Resilience** section (from `resilience.json`). Each row is one
experiment's result:
- **verdict**: what happened, e.g. `hangs_until_restored`.
- **severity**: `info` (behaviour worth knowing), `warning` (a user-visible problem such as a hang with no
  timeout), or `problem` (the service misreports its own state, or never comes back).
- **observation**: what happened, with numbers.
- **evidence**: the fault ids and trace ids it rests on.

The **chaos timeline** below the table plots every request's latency over time, with fault windows shaded and
failed requests marked with a cross.

## 5. Describe your own RAG service

Write a target file and run `xray scan --target my-rag.yaml`. The schema is `xray/target.py::TargetConfig`, and
unknown keys are errors. Full example: [targets/compliance-copilot.yaml](../targets/compliance-copilot.yaml).

```yaml
name: my-rag
base_url: http://localhost:8000          # must be localhost / private network (see the README's safety model)
ask:
  method: POST                           # POST | PUT | PATCH
  path: /ask
  body: {query: "{question}", stream: false}   # request template: exactly one value is "{question}"
  answer: $.answer                       # JSONPath (member and index steps only: $.a.b[0], $['a'])
  citations: $.sources                   # optional; omit if the service returns none
  citation_id_fields: [doc_id, title]    # optional: which fields identify a citation (default: all)
health_path: /health
rate_limit_rps: 2.0                      # <= 2
concurrency: 1                           # fixed at 1
timeout_s: 180
max_retries: 2                           # on 5xx and timeouts
cache: never_read                        # or `read` (reuse replies only if the deployment can't have changed)
questions: my_questions.toml             # question profile (see xray/profiles/india_tax.toml for the keys)
corpus_dir: docs/                        # optional local copy of the service's public documents
hardware:                                # optional, operator knowledge about the LLM server
  gpu_vram_gb: 6
  gpu_mem_bandwidth_gbps: 192
  ram_bandwidth_gbps: 38.4
faults:                                  # optional, default off
  enabled: true                          # AND pass --allow-faults on the command line
  container_prefix: myrag-               # only containers with this prefix are ever touched
  roles: {api: myrag-api-1, llm_server: myrag-ollama-1, vector_store: myrag-qdrant-1, control: myrag-redis-1}
  pause_s: 20                            # how long each pause lasts
max_requests: 300                        # per-scan caps: requests past them aren't sent
max_scan_minutes: 45
```

The question profile matters. Probes ask in-corpus questions (`in_*`), out-of-corpus ones (`ood_*`), `topics` and a
`multilingual` line. Whenever a probe's input isn't available, it reports `null` with a machine-readable `reason`:
no citations, no `hardware`, no `corpus_dir`, faults off, or a failed control check.

`roles` says which container is which. The `control` is a container the answers shouldn't depend on (a metrics
or cache service), so a pause there shows whether the app has dependencies it shouldn't.

## 6. Run the chaos experiments

```bash
xray chaos --target my-rag.yaml --allow-faults --label default --out runs
xray report runs/<run_id>        # adds a Resilience section and the chaos timeline
```

The experiments, in order:
1. A reference question. If it fails, nothing is injected.
2. Pause each non-API, non-LLM container for `pause_s` while a question is in flight.
3. Stop the model server. Under the stop: a `/health` check (if `health_path` is set), in-corpus questions, long ones, an out-of-corpus one,
   then a vector-store pause nested inside the stop.
4. Start the model server again, and time recovery (cold vs warm answer).
5. Restart the API, and time how long until `/health` is ok and what the first answer costs.

Every fault is undone in a `finally`.

`runs/<id>/resilience.json` holds one finding per experiment: hypothesis, verdict, severity, observation, and the
fault and trace ids it rests on. Verdicts and severities come from fixed rules in `xray/resilience/__init__.py`
(DECISIONS 81). For example, a question that waits more than 10 s for a paused dependency with no error is a
warning, and `/health` ok while every answer fails is a problem. `xray scan --allow-faults` runs the same
experiments as part of a full scan and writes the same file.

`xray chaos` refuses to start (exit 2) without both `--allow-faults` and `faults.enabled: true`. Like `scan`, it
refuses a non-private `base_url` unless you pass `--i-own-this-target`.

## 7. Scoring (only if you know the truth)

If you built the target yourself and have a ground-truth manifest of its real settings, score a finished run:

```bash
xray score runs/<run_id> --manifest my-manifest.json   # prints accuracy, points and the verdict counts
```

Scoring happens only after the scan, and probes can never read a manifest. Each of the 7 scored properties gets a
verdict:
- **correct**, **partial** or **wrong**, compared with the manifest;
- **no answer**, if X-Ray abstained.

From those verdicts: coverage = answered / cells, precision = correct / answered, accuracy = correct / cells. The
per-property rules (for example, top_k is correct if exact and partial if off by at most 2) are fixed in
[xray/scoring/README.md](../xray/scoring/README.md). Resilience findings are not scored: there is no manifest
for behaviour.

## 8. The Compliance Copilot lab (Windows, PowerShell)

This is the lab target used for every result in the README. Start the
[AI Compliance Copilot](https://github.com/Pranav-fscty/AI-Compliance-Copilot) with docker compose, then:

```powershell
xray scan --target targets/compliance-copilot.yaml --allow-faults --label default --out runs
xray score runs/<run_id> --manifest <the preset's ground-truth manifest>
```

`scripts/demo.ps1 -Gpu` scans every dev preset through the dashboard server (`$env:XRAY_TARGET_DIR` = the Copilot's
compose directory).

The offline analyses, regenerated from committed runs:

```bash
python scripts/analyze.py              # v1.0 scoring: docs/results/v1.0/summary.*, heatmaps
python scripts/resilience_report.py    # chaos findings: docs/results/v1.0/resilience.*
python scripts/chaos_inventory.py      # every fault window: docs/history/CHAOS_INVENTORY.md
```

## 9. Dashboard

`xray serve` reads `xray.toml` (see `xray.example.toml`) and only scans URLs in `server.allowed_targets`.

| Page | What it shows |
|---|---|
| Runs | every scan: status, target, preset, requests, findings, score |
| New scan | allowlisted target, probe choice, preset label, manifest; live progress over SSE |
| Run detail | findings with confidence bars and verdicts; each expands to its fault checks and evidence traces (raw JSON) |
| Scorecard | property × preset heatmap of correct / partial / wrong / no answer, plus accuracy |
| Chaos timeline | request latency over time with fault windows shaded; failed and changed answers marked |
| Compare | two runs side by side, changed properties highlighted |

![Chaos timeline in the dashboard](img/chaos.png)

## 10. CLI

```text
xray scan  --target T.yaml [--allow-faults] [--i-own-this-target] [--out runs] [--only NAME] [--label L]
xray chaos --target T.yaml --allow-faults [--i-own-this-target] [--out runs] [--label L]
xray replay RUN_DIR [--out runs]          # re-run probes on recorded replies (chaos is skipped: it needs live faults)
xray report RUN_DIR [--out FILE]          # self-contained HTML (inline CSS and SVG, no JavaScript)
xray score RUN_DIR --manifest FILE        # after the scan only; rules in xray/scoring/README.md
xray show RUN_DIR | ping | serve | probe  # probe/ping/serve use xray.toml (the pre-v1.0 config path)
```

`RUN_DIR` may also be a run id under `runs/`.

## 11. Development

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -m "not live"
.venv/bin/ruff check xray tests mock_target examples scripts
.venv/bin/mypy
.venv/bin/python scripts/replay_gate.py   # replays every evaluated run offline; scored values must not move
```

## 12. Limits

- Every result so far is from **one app** (the Compliance Copilot): 9 presets for inference, plus some earlier
  variants for chaos. Another stack may behave differently.
- Inference abstains a lot. chunk_size always abstains on that app, the reranker rarely commits to an answer, and
  without citations every retrieval property abstains. Confidence scores are uncalibrated.
- Chaos covers only pause, stop and restart: no network faults, disk faults or partial failures. "Slow" means
  more than 10 s, a fixed rule rather than your SLO.
- The faults take the target down briefly. Use a test deployment.

More: the README's [Limitations](../README.md#limitations), [RESULTS.md](RESULTS.md#known-issues-found-after-the-freeze)
and [resilience.md](results/v1.0/resilience.md).

## Layout

```
xray/
  probes/      baseline, llm, context, retrieval, chaos (+ base registry, common helpers)
  faults/      docker fault injector (allow-listed commands only)
  resilience/  chaos findings from fault windows + traces (fixed rules), timeline reconstruction
  scoring/     verdict rules vs the manifest (never imported by probes)
  server/      FastAPI app, run index (SQLite), jobs, templates, static (vendored htmx + Chart.js)
  client.py    async httpx: rate limit, concurrency, retries, total deadline, cache, traces, replay
  runner.py    one scan, shared by CLI and server
  report.py    static HTML report
  target.py    target YAML schema -> settings, private-network check
targets/       target files (compliance-copilot.yaml)
examples/toy_target/  second API shape for tests, CI and the quickstart (accuracy never reported)
mock_target/   simulated RAG app with known settings (tests)
tests/fixtures/dev_runs/  recorded dev scans for the regression gate
scripts/       analyze.py, resilience_report.py, chaos_inventory.py, chaos_runs.py, regression_gate.py,
               replay_gate.py, v11_effect.py, record_demo.py, demo.ps1
docs/results/v1.0/  the v1.0 evaluation and resilience findings, with per-run copies of the traces
docs/results/v1.1/  post-hoc effect of the v1.1 fixes on the same runs
docs/results/phase-b/  earlier chaos runs (opaque variants v1–v5), kept as resilience evidence
docs/history/  old status and progress files, audit, chaos inventory
```
