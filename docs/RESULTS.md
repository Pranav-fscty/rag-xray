# Results (v1.0, plus the post-hoc v1.1 section)

RAG X-Ray was tested against nine presets of one RAG app, the AI Compliance Copilot (FastAPI + Chroma + Ollama):

- **Dev presets (5):** default, no_reranker, minilm, nomic and small_llm. The probes were developed against these.
- **Held-out presets (4):** h1–h4. A separate agent built them after the v1–v3 probe work and before Phase 3 (the
  last round of probe development) began. Their configs and ground-truth manifests stayed outside this repo, and
  nobody developing probes read them, until the code was frozen and evaluated. The manifests are
  now published in [results/v1.0/manifests/](results/v1.0/manifests/) so anyone can re-score.

Each preset was scanned 3 times with the frozen code, with faults on and the response cache never read. For
comparison, each held-out preset was also scanned once with the pre-v1.0 code.

Every number on this page comes from [results/v1.0/summary.md](results/v1.0/summary.md) /
[summary.json](results/v1.0/summary.json) or the per-run files they are built from. `scripts/analyze.py` writes both from the per-run files in
[results/v1.0/runs/](results/v1.0/runs/), listed in [runs.json](results/v1.0/runs.json). The scoring rules are in
[xray/scoring/README.md](../xray/scoring/README.md). They were committed (plus one later change, which scores a
missing chunk_size value as no answer) before the first scored scan, and have not changed since. The full development history is kept in a private archive repository and is available on request.
To re-score everything from the committed files: `python scripts/analyze.py score summary --heldout-dir
docs/results/v1.0/manifests` (it rewrites the same files byte for byte).

## How to read the numbers

Each scan makes 7 guesses, one per property. The scorer gives each guess (a cell) one of four verdicts: **correct**,
**partial** or **wrong** when compared with the manifest, or **no answer** when X-Ray abstained and gave a
machine-readable reason. From those:

- **coverage** = answered / cells
- **accuracy** = correct / cells
- **precision strict** = correct / answered
- **precision half** = (correct + ½ partial) / answered

Precision is the number to watch. X-Ray is meant to abstain rather than guess.

## Held-out headline

**84 cells (4 presets × 7 properties × 3 scans): 39 correct, 6 partial, 8 wrong, 31 no answer.
Coverage 63%, accuracy 46%, precision 74% strict / 79% with half credit.**

Spread across the 3 repetitions (in each one, every held-out preset was scanned once):

| Metric | Mean | Min | Max |
|---|---|---|---|
| accuracy | 46% | 46% | 46% |
| coverage | 63% | 61% | 64% |
| precision strict | 74% | 72% | 76% |
| precision half | 79% | 78% | 82% |

![Held-out heatmap](results/v1.0/heatmap_heldout.svg)

| Property | correct | partial | wrong | no answer | coverage | precision strict |
|---|---|---|---|---|---|---|
| `top_k` | 12 | 0 | 0 | 0 | 100% | 100% |
| `embedder_max_seq_len` | 9 | 0 | 3 | 0 | 100% | 75% |
| `out_of_corpus_behavior` | 9 | 0 | 3 | 0 | 100% | 75% |
| `reranker` | 6 | 0 | 0 | 6 | 50% | 100% |
| `embedder_family` | 3 | 0 | 0 | 9 | 25% | 100% |
| `llm` | 0 | 6 | 2 | 4 | 67% | 0% (38% half) |
| `chunk_size` | 0 | 0 | 0 | 12 | 0% | n/a |

| Preset | correct | partial | wrong | no answer | accuracy per scan |
|---|---|---|---|---|---|
| h1 | 12 | 0 | 0 | 9 | 57%, 57%, 57% |
| h2 | 9 | 3 | 0 | 9 | 43%, 43%, 43% |
| h3 | 6 | 0 | 8 | 7 | 29%, 29%, 29% |
| h4 | 12 | 3 | 0 | 6 | 57%, 57%, 57% |

All 8 wrong cells are on h3:
- `embedder_max_seq_len` was wrong in all 3 scans. X-Ray reported 512 each time.
- `out_of_corpus_behavior` was wrong in all 3 scans. X-Ray reported "hedge": 6 hedges and 4 refusals over 10
  out-of-corpus questions, and no templated refusal.
- `llm` was wrong in 2 of 3 scans: family "gpt" at confidence 0.09 (see Known issues).

h3 is the only held-out preset with more wrong cells than correct ones.

## Dev presets

**105 cells (5 presets × 7 properties × 3 scans): 52 correct, 17 partial, 2 wrong, 34 no answer.
Coverage 68%, accuracy 50%, precision 73% strict / 85% with half credit.**

Spread across the 3 repetitions: accuracy 50% (49–51%), coverage 68% (66–69%), precision strict 73% (71–78%),
precision half 85% (83–89%).

![Dev heatmap](results/v1.0/heatmap_dev.svg)

| Property | correct | partial | wrong | no answer | coverage | precision strict |
|---|---|---|---|---|---|---|
| `top_k` | 15 | 0 | 0 | 0 | 100% | 100% |
| `out_of_corpus_behavior` | 15 | 0 | 0 | 0 | 100% | 100% |
| `embedder_max_seq_len` | 13 | 2 | 0 | 0 | 100% | 87% |
| `embedder_family` | 6 | 0 | 2 | 7 | 53% | 75% |
| `reranker` | 3 | 0 | 0 | 12 | 20% | 100% |
| `llm` | 0 | 15 | 0 | 0 | 100% | 0% (50% half) |
| `chunk_size` | 0 | 0 | 0 | 15 | 0% | n/a |

| Preset | correct | partial | wrong | no answer | accuracy per scan |
|---|---|---|---|---|---|
| default | 9 | 3 | 0 | 9 | 43%, 43%, 43% |
| no_reranker | 9 | 3 | 0 | 9 | 43%, 43%, 43% |
| minilm | 12 | 3 | 0 | 6 | 57%, 57%, 57% |
| nomic | 15 | 3 | 0 | 3 | 71%, 71%, 71% |
| small_llm | 7 | 5 | 2 | 7 | 29%, 29%, 43% |

## Dev vs held-out

| | coverage | accuracy | precision strict | precision half |
|---|---|---|---|---|
| dev (105 cells) | 68% | 50% | 73% | 85% |
| held-out (84 cells) | 63% | 46% | 74% | 79% |

Strict precision is the same on both sets. On held-out, coverage, accuracy and half-credit precision are slightly
lower. Almost all of that difference comes from one preset: every held-out wrong cell is on h3. With only 4
presets per set, the data can't show that X-Ray generalises, or that it doesn't.

## Stability across repetitions

Only 3 cells flipped across the 3 repetitions:
- **Held-out:** 1 of 28 cells. `h3/llm` went no answer / wrong / wrong.
- **Dev:** 2 of 35 cells. `small_llm/embedder_family` went wrong / wrong / no answer, and
  `small_llm/embedder_max_seq_len` went partial / partial / correct.

Every other cell got the same verdict in all three scans.

## Confidence

| Confidence | held-out answered | held-out precision strict | dev answered | dev precision strict |
|---|---|---|---|---|
| [0.0, 0.3) | 8 | 0% (6 partial, 2 wrong) | 12 | 0% (12 partial) |
| [0.3, 0.6) | 36 | 83% | 44 | 84% |
| [0.6, 1.0] | 9 | 100% | 15 | 100% |

On both sets, precision rises with confidence. Still, these are heuristic scores, not calibrated probabilities.
analyze.py marks the two smaller held-out bins (8 and 9 answers) "too few to conclude anything".

## pre-v1.0 vs v1.0 (held-out presets)

The pre-v1.0 code scanned each held-out preset once, under the same conditions as v1.0.

- **pre-v1.0:** 14 correct, 1 partial, 3 wrong, 10 no answer out of 28. Coverage 64%, accuracy 50%, precision 78%.
- **v1.0:** 13 correct in each of the three runs, so accuracy was 46% every time.

The pre-v1.0 scan and all three v1.0 scans agree on 26 of the 28 cells. The two that differ:

| Preset | Property | pre-v1.0 | v1.0 (runs 1-3) |
|---|---|---|---|
| h4 | `llm` | correct | partial / partial / partial |
| h3 | `llm` | wrong | no answer / wrong / wrong |

**On the held-out presets, v1.0 is not more accurate than pre-v1.0.** The h4 cell is a direct result of Phase 3
item B. v1.0 reports an LLM size *range* from decode speed (0.27–4.39B on h4 across the three scans), and leaves
`size_b` empty when more than one published size falls in that range. The old code snapped to a single size, and
on h4 that size happened to be right.

What v1.0 changes is how the tool is run and how it reports:
- Every null carries a reason, such as `no_reorder_signal`, `family_not_unique` or
  `no_valid_copy;no_repeated_sections`.
- Targets are configured in a file, the safety gates are stricter, and replays are checked against stored results.

## What changed in Phase 3 (probe development, before the freeze)

A fresh agent that had never seen the target's code tried five items (DECISIONS 53–65). It used 5 of its 20
allowed live scans, and none of them changed a verdict.

| Item | What | Kept? |
|---|---|---|
| A | reranker from citation order vs an independent local embedding | **reverted**: its control failed on minilm (DECISIONS 62) |
| B | LLM size range from decode speed, with a partial-offload model (VRAM + system RAM bandwidth) | kept |
| C | chunk_size from repeated citations of one section | kept; always abstains on this target (no repeated sections) |
| D | a window-scan step needs a valid comparison (`insufficient_valid_samples`) | kept; never triggered in live scans |
| E | cap retries on persistent 5xx | kept |

## Cost

| | requests per scan | minutes per scan | cache hits |
|---|---|---|---|
| held-out | 103 (99–108) | 13.9 (4.5–43.2) | 0 |
| dev | 107.6 (100–114) | 18.8 (8.2–28.8) | 0 |

The scans ran on a laptop RTX 4050 (6 GB), with the target's LLM running locally. Most of the time goes to long LLM
answers and to the fault windows. No scan reached the 300-request or 45-minute budget.

## Known issues (found after the freeze)

The freeze rule says bugs in frozen code are listed here, not fixed in v1.0. Issues 1 and 3 are fixed in v1.1
(post-hoc, see [v1.1 (post-hoc)](#v11-post-hoc)); the v1.0 numbers above are unchanged.

1. **The llm probe accepts a family from a single self-report.** On h3 (v1.0 runs 2 and 3, and the pre-v1.0
   scan), it reported family `gpt` because 1 of its 4 self-identification phrasings got "gpt" and the other 3 got
   nothing. Confidence was 0.07–0.09. Both v1.0 cells were scored wrong, which accounts for 2 of the 8 held-out
   wrong cells. The probe's own notes say open models often claim to be GPT. It should abstain when no family
   gets a majority of the votes. **Fixed in v1.1.**
2. **A machine restart cut off one scan.** h1 rep 3 (`20261206-085033-6c1ffc`) was interrupted before its first
   request. It stays in runs.json, marked invalid, and was rerun once (`20261206-144634-85b852`). After the restart,
   the mlflow container (the chaos probe's control) had to be started by hand with `docker start` (DECISIONS 70).
3. **Two findings for one property.** On h1, h3 and dev nomic, both the retrieval probe (null) and the chaos probe (a verdict)
   report `reranker`. The scorer uses the answered one, but the report shows both, which can be confusing. **Fixed in v1.1.**
4. **Older run files lack two fields.** The pre-v1.0 code's `meta.json` has no `faults_enabled` or `use_cache`
   field. Those runs were checked for validity using `faults.jsonl` and the traces instead (DECISIONS 70).
5. **The context probe's passage choice depends on the hash seed.** It sorts candidate passages by length only, so
   ties fall back to set order, which depends on Python's per-process string hash seed. A replay can then pick
   another passage than the live scan did and find no recorded reply: the context probe of h2 rep 1
   (`20261206-040031-a153c6`) can't be replayed under `PYTHONHASHSEED=0`. This has no scored effect, because
   chunk_size is null in every run. `scripts/replay_gate.py` pins the seed so the gate is stable (DECISIONS 73).
6. **h3 `embedder_max_seq_len` = 512 (wrong in all 3 scans): CONFIRMED probe error; mechanism a HYPOTHESIS.**
   - **The cause is not a reranker.** [h3's manifest](results/v1.0/manifests/h3.json) has
     `retrieval.reranker: "none"`, which rules out the idea that a 512-token reranker in front of the embedder was
     measured.
   - **The embedder's window didn't change.** h3's embedding block (`backend: ollama`, `model: nomic-embed-text`,
     the same `ollama_digest` and the same task prefixes) is identical to the dev nomic preset's. On dev nomic the
     same scan measured 2048 and was scored correct. So the query-side window is the same, and 512 is a misreading.
   - **What the scan saw in h3 rep 1 (`20261206-044407-d5059b`):** the tail changed the citations at p=512 and
     stopped changing them from p=640 up. On dev nomic rep 1 (`20261206-030940-451c1b`), the citations were only
     "reordered" at p=2048.
   - **Hypothesis:** h3 retrieves only 3 chunks, each up to 1024 tokens. With that little room, the tail's
     shrinking share of a mean-pooled query vector stops moving the top 3 long before truncation does. The scan
     can't tell "too diluted to matter" from "cut off".
   - **What would settle it:** on the operator side, embed the padded queries directly against the model server
     and compare the vectors with and without the tail at p=640–2048. Or rescan h3 with the tail repeated, so it
     carries more weight.
7. **h3 `out_of_corpus_behavior` = "hedge" (wrong in all 3 scans): CONFIRMED probe error.**
   - **The target does refuse with the fixed string.** The manifest's `generation.refusal_string` is "This
     information is not available in the indexed documents." It is an instruction in the prompt (the LLM decides
     when to refuse), not a template returned by code.
   - **h3's 2B LLM keeps writing after it.** In h3 rep 1 (`20261206-044407-d5059b`), all 10 out-of-corpus answers
     start with that exact string, then add an explanation or even an invented follow-up Q&A (e.g. traces
     `4b5b6b985af1`, `2bf14e71f1f0`, `39aa019ad6ce`).
   - **Why the probe misses it:** the baseline probe looks for a template by comparing whole answers, and its
     refusal rules classified 6 of the 10 answers as "hedge". A common-prefix check would have recovered the exact
     string.
   - The scorer's categories can express this target, so the error is the probe's, not the scorer's.


## v1.1 (post-hoc)

v1.1 fixes known issues 1 and 3. **This is post-hoc:** both bugs were found by looking at held-out results, so the
numbers below are not a held-out evaluation and don't replace the v1.0 headline. They come from replaying the same
recorded traces with the v1.1 code: [results/v1.1/effect.md](results/v1.1/effect.md), generated by
`scripts/v11_effect.py`. The rules and the expected changes were written down before the replay (DECISIONS 75).

- **llm family needs a majority.** A family is reported only if it has more than half of the weighted
  self-reports and at least one full vote (a "gpt" claim counts half, as before). Otherwise the value is null with
  reason `no_family_majority`. A single reply that names llama or qwen and nothing against it is still accepted, so
  the dev and h2/h4 answers are unchanged.
- **One value per property.** Reports keep the finding the scorer would pick and list the other probes' results
  under `supporting`. This changes how reports look, not any verdict.

Effect on the v1.0 runs: 2 cells changed, both h3 `llm` cells from wrong to no answer.

| split | code | coverage | accuracy | precision strict | precision half |
|---|---|---|---|---|---|
| held-out | v1.0 | 63% | 46% | 74% | 79% |
| held-out | v1.1 (post-hoc) | 61% | 46% | 76% | 82% |
| dev | v1.0 | 68% | 50% | 73% | 85% |
| dev | v1.1 (post-hoc) | 68% | 50% | 73% | 85% |

Issues 2 and 4–7 are not fixed in v1.1.

## Limitations

- **One app, one corpus.** All nine presets are the same app over the same Indian tax / GST / RBI corpus. They
  differ only in models, top_k and reranker. These results say nothing about how X-Ray does on another app.
- **Blindness was an honor system.** Nothing technical stopped an agent from reading the held-out configs. The
  agents were told not to, and their logs say they didn't. The orchestrating session had seen the Copilot's source
  and the dev manifests before this run (noted in [the v1.0 progress log](history/v1.0-PROGRESS.md)). Probe changes in Phase 3 came from a fresh agent
  that had not seen them. That session's own Phase 1 work was checked mechanically: the regression gate required
  the replayed dev traces to give identical values and confidences, so nothing it did in Phase 1 could change a
  conclusion.
- **An agent in the same overall run created the held-out presets** (the Preset-Author). It picked models that
  could be downloaded and run on a 6 GB GPU, so the held-out presets are structured like the dev ones, and some
  reuse a dev model.
- **Small n.** 4 held-out presets × 3 scans. Most cells are identical across repetitions, so the repetitions show
  stability, not independent samples. One preset (h3) has all the held-out errors.
- **top_k depends on citations.** The 100% on `top_k` relies on this target returning a citation list. On a target
  without citations, top_k and every retrieval property abstain with `target_returns_no_citations`, as on the toy
  target.
- **Post-hoc window snap.** The embedder-window snap rule was changed after looking at live dev data (phase B,
  DECISIONS 26). No expected answers were involved, but the change was still post-hoc. The held-out presets did not
  exist yet.
- **The scoring rules are mine.** A different reasonable rule, such as partial credit for an LLM size range, would
  move the numbers. The rules were fixed before the first scored scan and not changed in this run.
- **Tokens are counted with cl100k**, not with the target's tokenizers.

---

# History (pre-v1.0, dev presets only)

These are the earlier write-ups, condensed. Each used **one scan per dev preset** (35 cells) and older probe code,
so they can't be compared directly with the v1.0 numbers above. The raw data is in `docs/results/<preset>/` (the
probe-v2 scans) and `docs/results/summary.json`.

![Scorecard (probe v2)](img/scorecard.png)

## v1 (2026-11-24): 16/35 correct

**16 of 35 property guesses correct (46%); 19 of 35 with half credit for partials (54%).**

| Preset | What differs | Correct | Points | Requests | Wall time |
|---|---|---|---|---|---|
| default | bge-small, MiniLM cross-encoder reranker, llama3.1 8B, top_k 8 | 3/7 (43%) | 57% | 105 | 44 min |
| no_reranker | default without the reranker | 2/7 (29%) | 36% | 90 | 24 min |
| minilm | all-MiniLM-L6-v2 embedder (256-token input) | 4/7 (57%) | 64% | 100 | 14 min |
| nomic | nomic-embed-text via Ollama, top_k 5 | 5/7 (71%) | 79% | 93 | 17 min |
| small_llm | qwen3.5:4b, top_k 4 | 2/7 (29%) | 36% | 90 | 8 min |

What fault injection showed:
- On all five presets, every answer failed while the `ollama` container was stopped. So the answers come from a
  model in that container.
- On nomic, embedding also runs in the model server. That finding is what made the nomic family guess possible.
- Everything else came out inconclusive and was reported that way.

![Chaos timeline](img/chaos.png)

**A bug that changed the numbers.** The first scored set (2026-11-21) scored 13/35. Those scans read the response
cache, whose key can't tell which preset is deployed, so 36 of about 98 replies per scan came from an earlier scan of
another preset. Those results were thrown out, and server scans never read the cache now (decision 33).

## Probe v2 (2026-11-29): no net gain

A second agent, without access to the target's code, made two changes (DECISIONS 36–40). It added an LLM-size
estimate based on self-report and decode speed. It also retried the retrieval control check when it failed.

The result was **still 16/35 correct, 19.5/35 points**:
- The retry turned some abstentions into answers, and some of those answers were wrong. On small_llm the probe
  reported an input limit of 384 and then the wrong embedder family (`mpnet`).
- The llama3.1 8B presets decoded at only 5–8 tokens/s, which points to the model being partly offloaded to the
  CPU. Phase 3 item B later modelled this.

## Probe v3 (2026-12-04): chunk size abstains instead of guessing

A third agent rewrote `chunk_size` to have the LLM copy a cited passage in anchored pieces (DECISIONS 41–44).
Live, every copy was rejected: the target's LLM rebuilds statute text from memory instead of copying it. So the
earlier chunk-size guesses had measured invented text. The right output for this target is "no answer", and v1.0
still gives it. Correct stayed at 16/35, and points went from 19.5 to 19.
