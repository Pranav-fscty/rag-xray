# Architecture

## Inventory before v1.0 (Phase 0)

### Entry points
- `xray` CLI (`xray/cli.py`, typer; `[project.scripts] xray = "xray.cli:app"`):
  `ping`, `probe [--only] [--no-cache] [--replay RUN] [--label] [--manifest]`, `show RUN`, `score RUN --manifest F`,
  `report RUN --html`, `serve`.
- `xray serve` → `xray/server/app.py` (FastAPI + HTMX dashboard). Scans run in `xray/server/jobs.py`, always with
  `use_cache=False`, only against `server.allowed_targets`.
- `scripts/demo.ps1`: starts the Copilot, exports manifests, runs `xray probe` per preset.
- One scan = `xray/runner.py::run_scan(settings, probe_names, ...)`, shared by CLI and server. It writes
  `runs/<run_id>/{meta.json, traces.jsonl, faults.jsonl, report.json}`.

### How a scan is configured
`xray/config.py::Settings` (pydantic-settings): defaults < `xray.toml` (gitignored) < `XRAY_*` env vars.
- `target_url`, `concurrency` (1), `rps` (2.0), `timeout_s` (180), `max_retries` (2), `backoff_base_s`.
- `[adapter]` (`AdapterConfig`): `ask_method`, `ask_path`, `question_field` (dotted path in the request body),
  `extra_body`, `answer_path` / `citations_path` (dotted paths; unset = auto-detect common keys),
  `stream_text_path`, `health_path`.
- `[faults]`: `enabled`, `container_prefix` (required when enabled), `pause_s`, `health_timeout_s`.
- `[hardware]`: `bandwidth_gbs`, `vram_gb` (llm probe's decode-speed size estimate).
- `question_profile`: question lists (`xray/profiles/<name>.toml`), default `india_tax`.
- `[server]`: host, port, allowlist, manifests dir, index DB.

### Where Compliance-Copilot specifics live
| Specific | Where | Kind |
|---|---|---|
| URL `http://localhost:8000` | `Settings.target_url` default, `ServerConfig.allowed_targets` default, `xray.example.toml` | config default |
| `POST /ask`, body `{"question": ...}` | `AdapterConfig` defaults (`ask_path`, `question_field`) | config default |
| reply `answer` / `citations` keys | `xray.toml` `[adapter]`; otherwise auto-detected from generic key lists in `xray/adapters` | config |
| `/health` | `AdapterConfig.health_path` default | config default |
| `{source, section}` citation shape | nowhere by name: `xray/probes/common.py::cites` turns any dict citation into the tuple of its values in key order, so `{source, section}` becomes `(section, source)`; `section_text` takes the longest field | generic, implicit |
| Indian tax / GST / RBI questions | `xray/profiles/india_tax.toml` (default `question_profile`) | data |
| container names (`compliance-copilot-{api,ollama,chroma,mlflow}-1`) | not in code: `xray/probes/chaos.py::ROLES` sorts `docker ps` names into api / llm / vector / other by regex; `faults.container_prefix` set in `xray.toml` | regex heuristic |
| embedders an LLM server hosts | `chaos.py::OLLAMA_EMBEDDERS` | public knowledge |
| GPU bandwidth / VRAM | `xray.toml [hardware]` (RTX 4050 Laptop: 192 GB/s, 6 GB) | config |

### Replay tooling
- `xray probe --replay RUN` re-runs probes on `runs/RUN/traces.jsonl` without network. Requests are matched by
  `request_key = sha256([target_url, adapter.fingerprint(), method, path, body])`, where the fingerprint hashes only
  the request-side adapter fields (`ask_method`, `ask_path`, `question_field`, `extra_body`). Final attempts only,
  FIFO per key. A request that was never recorded raises `ReplayMiss`.
- The chaos probe is skipped on replay (it needs live faults).
- Recorded traces of the dev scans live in the gitignored `runs/`; `docs/results/<preset>/` keeps report, score,
  manifest and faults per preset, not traces.

### Black-box enforcement
- `tests/test_blackbox.py`: probes may not import `xray.scoring` or name a manifest; an audit hook fails any probe
  file open outside the repo or inside `ground_truth/`, `docs/results/`, `xray/scoring/`.
- `xray/faults/__init__.py::run_docker`: only `docker ps --format {{.Names}}\t{{.Status}}` and
  `pause|unpause|stop|start|restart <name>`; a static test checks every docker call site under `xray/`.

## v1.0 (Phase 1): general tool

```
target.yaml ──xray/target.py (TargetConfig, extra=forbid)──> Settings
                                                               │
xray scan ── safety: is_private(base_url) or --i-own-this-target; faults = config.enabled AND --allow-faults
   │
   └─ runner.run_scan(settings, probes, allow_faults, target_yaml, target_dir)
         ├─ XrayClient: rate limit (<= 2/s), concurrency 1, retries, budget (max_requests, max_scan_s),
         │              cache read only if `cache: read`, traces.jsonl
         ├─ probes in order: baseline, llm, retrieval, context (order=1), chaos (needs_faults, last)
         ├─ missing(): a null finding with a reason for every property nobody reported
         └─ runs/<id>/{meta.json, target.yaml, traces.jsonl, faults.jsonl, report.json}
xray replay RUN_DIR ── run's target.yaml (relative paths from meta.target_dir) + recorded traces, no network
xray report RUN_DIR / xray score RUN_DIR --manifest F
```

- Target-specific facts now live only in target files: `targets/compliance-copilot.yaml` (lab target) and
  `examples/toy_target/target.yaml` (second API shape). The request template's `{question}` path becomes the
  adapter's `question_field`; the rest becomes `extra_body`, so replay keys of old scans still match.
- Citation identities: `ask.citation_id_fields` cuts dict citations down to those keys in the adapter; probes see
  only identities.
- Container roles: `faults.roles` (`api`, `llm_server`, `vector_store`, `control`) replace the name regex when set.
- Null policy: `Finding.reason` (machine-readable) on every null value and on an llm value with a null size.
  Probes that need citations check `citations_exposed()` first and abstain with `target_returns_no_citations`.
- Regression gate: `scripts/regression_gate.py` replays `tests/fixtures/dev_runs/` (5 dev scans + 3 context scans)
  and requires identical values and confidences; result in `docs/results/v1.0/regression_gate.json`; also a test.
  After probe v4 (Phase 3 item B, DECISIONS 60) the llm rows were dropped by design; 13 rows remain.
- Evaluation pipeline: `scripts/analyze.py collect score summary [--heldout-dir DIR]`. `collect` copies each run
  listed in `docs/results/v1.0/runs.json` to `docs/results/v1.0/runs/<id>/` (report, meta with a repo-relative
  `target_dir`, faults, trace stats, and the traces and target.yaml needed for replay). `score` scores each run against its manifest; for held-out runs it strips the
  truth from score.json and redacts it from rule text. `summary` writes summary.json/.md and the two SVG heatmaps.
  The held-out manifests were kept outside the repo until the v1.0 results were final; they are now published in
  `docs/results/v1.0/manifests/`.
- Frozen paths from the freeze point to the v1.0.0 release (DECISIONS 66): xray/probes, xray/faults, xray/scoring,
  xray/client.py. The full development history is kept in a private archive repository and is available on request. v1.1 changed `xray/probes/llm.py` post-hoc (DECISIONS 75).
- Replay gate: `scripts/replay_gate.py` replays every evaluated run offline and must equal
  `docs/results/v1.0/replay.json` (DECISIONS 73); `scripts/v11_effect.py` scores the v1.1 replay (post-hoc).
