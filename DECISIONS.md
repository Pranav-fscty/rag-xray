# Decisions (phase-a2)

Taken without the owner available; each one is the most reasonable default I could see. Revisit any of them.

1. **Retry policy lives on the probe class** (`Probe.max_retries`, `None` = settings default). The client looks the
   probe up in the registry by its `probe=` name, so a fault probe only declares `max_retries = 0` and can't forget
   to pass it per request. Names not in the registry (e.g. `ping`) get the settings default.
2. **One trace line per attempt.** Each attempt has its own `trace_id`, `attempt` (1-based, 0 = cache hit),
   `attempts` (total) and `final`. Findings cite only the final attempt; replay uses only `final` lines (old traces
   without the field count as final).
3. **"Latency probe" = a probe whose `properties_targeted` contains `latency_profile`.** The client never reads the
   cache for it (fresh replies are still written). The latency finding also drops any `cache_hit` response defensively.
   Consequence: `baseline` no longer reads the cache at all, so `--no-cache` makes no difference for it.
4. **Streaming**: content types `text/event-stream`, `application/x-ndjson`, `application/jsonl` are parsed into
   events (SSE `data:` payloads, NDJSON lines; `[DONE]` dropped); the answer is the concatenation of each event's
   text piece (`adapter.stream_text_path`, or auto-detected from delta/token/text/content/... incl. OpenAI
   `choices[0].delta.content`); citations come from the last event that has them. Shortcut: a target that re-sends
   the cumulative text in each event would be duplicated. Every reply records `chunk_times_s` (arrival time of each
   body chunk); `ttfb_s` = first chunk. Cache entries don't store chunk times (cache hits never feed latency anyway).
5. **Mock streaming mode is per request** (`{"stream": true}` in the body), like real RAG apps; the streaming test
   runs the mock on a real uvicorn on a free localhost port because `httpx.ASGITransport` buffers the whole body.
6. **Target cache vs temperature 0**: the determinism questions get a run-unique suffix `(ref <nonce>-<i>)` so they
   are new to an exact-match cache, are asked once, then 3 more times after the first finished. Identical answers
   with median repeat latency < 0.5 x first latency for every group => `target_response_cache`; none => `fixed_generation`;
   some => `mixed`. The nonce is stored in each trace so `--replay` rebuilds the same questions. Limitation: a
   semantic cache that already knew the base question looks like temperature 0. Cost: 12 instead of 9 requests.
7. **Question profiles** are TOML files in `xray/profiles/` (`india_tax` = the old hard-coded lists, the default),
   selected by `question_profile` (name or path). Groups are recognised by prefix: `in*` = in corpus, `ood*` = not;
   `determinism` is required.
8. **Tokenizer**: tiktoken `cl100k_base`, with its encoding file vendored in `xray/_tiktoken/` (1.7 MB, marked binary in
   `.gitattributes`) so it never downloads and never reads outside the repo; if tiktoken or the file is missing it
   falls back to chars/4. The tokenizer used is named in the latency finding. It is still not the target's tokenizer.
   Added `tiktoken==0.14.0` (+ its deps regex, requests, urllib3, charset-normalizer) to requirements.
9. **"Uncalibrated"**: `Report.confidence_scale` states it in every report.json and `xray show` prints
   `confidence 0.xx (uncalibrated)`. Scores themselves are unchanged (no tuning).
10. **Runtime file guard**: a `sys.addaudithook` hook in `tests/test_blackbox.py` records `open`/`os.listdir`/
    `os.scandir`/`glob.glob` paths while each registered probe runs against the mock (after a warm-up run so lazy
    imports of stdlib/site-packages don't count, and with the tokenizer cache cleared so its file is re-opened under
    the guard). It fails on any path outside the repo, and asserts it did see the tokenizer file (not vacuous). It is
    a test, not a production sandbox.
11. **Live runs use concurrency 1** (`xray.toml`), under the brief's limit of 2, so latencies have no self-inflicted
    queueing. `xray.toml` already pinned `answer_path`/`citations_path`; to record the auto-detected shape I ran the
    adapter's auto-detection offline on the recorded ping reply instead of sending extra requests.

# Decisions (phase-b)

Taken without the owner available. Every number below that looks like a threshold is a guess, not tuned to any
expected answer (there is none).

12. **Probe split**: `llm` (llm), `context` (top_k, chunk_size), `retrieval` (embedder_family, embedder_max_seq_len,
    reranker), `chaos` (fault confirmations). Shared helpers in `xray/probes/common.py`. Topics and translations
    for the probes come from the question profile (`topics`, `multilingual` keys), not from code.
13. **Citations are the main instrument**: `(source, section)` lists, compared exactly (ordered), as sets (Jaccard)
    or counted. Assumes they reflect the retrieved chunks. The live target's `section` field is the first line of
    the chunk (up to ~130 chars), so it also gives real corpus snippets for padding and passage references.
14. **Embedder window scan uses real corpus snippets as padding** (section texts cited for topic A only), not
    filler words: neutral filler diluted the query below the target's relevance threshold (no citations), and
    repetitive text made the target's LLM loop until our timeout, after which the target stayed busy for minutes.
    The scan compares two different topic tails after p tokens of padding; binary search over common window sizes
    (128 ... 8192), then 2 bisection steps. p is counted in cl100k tokens; the bracket is snapped to the common size
    nearest its middle within [0.85 x last visible, 1.2 x first invisible] (two-sided because the embedder's own
    tokens differ from cl100k either way; changed after the live scans, see 26).
15. **Embedder family = feature match against public specs** (cased tokenizer, multilingual, max length) in a
    small table in `retrieval.py`. Ambiguous matches return `null` with the candidates in the notes, rather than
    picking one (e.g. 512 + uncased + English-only fits minilm/mpnet/bge/e5/gte/mxbai).
16. **chunk_size via one capped verbatim copy** (300 words, 150 s timeout). Uncapped copies took >240 s on the live
    target and blocked it. Only copies that start with the requested passage count; a copy that reaches the cap
    gives `null` (chunk is longer). Weakest probe, by design.
17. **top_k = max citation count**, confidence higher when the count is constant; the LLM's own passage count is
    support only (live: it said 5 with 8 citations).
18. **LLM family = self-identification vote**, gpt/openai at half weight (open models often claim GPT). Persona
    prompts can hide it completely; then `null`.
19. **Faults**: one `FaultInjector` (`xray/faults/`), async context manager, restore in `finally` (pause->unpause,
    stop->start, restart->start no-op). `run_docker` refuses anything but `ps --format {{.Names}}\t{{.Status}}`
    and `pause|unpause|stop|start|restart <name>`; only containers with `faults.container_prefix` are touched, and
    `docker compose run` one-off containers (`-run-<hex>`) are skipped. Nested faults restore the outer fault_id.
    Windows (+ an `observed` dict with results) go to `runs/<run_id>/faults.jsonl`, rewritten as results arrive.
20. **fault_id on traces** = the fault active when the request was sent (or when it finished). Old traces without
    the field still load (readers use `.get`).
21. **Chaos runs last** (CLI orders probes with `needs_faults` last) and reads `client.findings` (the report's list)
    to append `confirmations` in place; if nobody guessed a property it returns a stub finding. It returns its own
    `reranker` finding when its timing test gives a verdict, so a report can hold two reranker findings (black-box
    and fault-based); both are kept rather than merged.
22. **Container roles from names only** (`docker ps`): api/app/server, ollama/vllm/..., chroma/qdrant/..., other.
23. **Embedder location test**: stop the LLM server, then pause the vector store under one request. Hang = the
    request got past embedding without the LLM server (embedder elsewhere); immediate failure = embedding needs it.
    Chosen over pure error timing because DNS/connect failure time would be in both paths.
24. **Live scans use `--no-cache`**: the cache key has no notion of the deployed variant.
25. **Operator recoveries**: during development the target's LLM got stuck twice on my exploratory prompts; I
    restarted the API container (an allowed command) to recover. Logged in STATUS.md.
26. **Post-scan re-derivation**: after the five scans I fixed three rules (two-sided window snap, no reranker verdict
    from slow-failure timing, determinism null when every group failed) and re-derived the affected findings offline
    from recorded traces and fault observations, keeping the originals as `report.orig.json`. No new requests. A
    second v2 scan on the final code reproduced every v2 value.
27. **Chaos injects nothing if the target already fails** without faults (v3 answered 500 to every question).

# Decisions (service, dashboard, scoring)

28. **Scoring rules were committed before any scored scan** and only changed once afterwards, to return
    `no_answer` instead of crashing on a chunk_size value without a token count (no verdict changed). See
    `xray/scoring/README.md`. The full development history is kept in a private archive repository and is available on request.
29. **Scans run in a worker thread with their own event loop**, so a blocking docker call in the chaos probe never
    stalls the web server; progress events cross back with `call_soon_threadsafe`.
30. **The JSONL files stay the record; SQLite is only an index**, rebuilt from `runs/` at startup.
31. **Allowlist = exact URL match**, loopback bind by default, one scan at a time (a GPU-bound target would make
    parallel scans skew each other's latencies), at most 10 queued.
32. **Manifests are read only from `server.manifests_dir`** (no path traversal), only by scoring, and only after the
    scan has finished.
33. **Server scans never read the response cache.** The first full set of scored scans did, and 36 of ~98 replies per
    scan were served from an earlier scan of a *different* preset (the cache key is URL + request, blind to what's
    deployed). Those results were thrown away and all five presets rescanned. CLI scans keep the cache unless
    `--no-cache`.
34. **Total request deadline** (`asyncio.wait_for`) on top of httpx's per-operation timeout: a live request ran for
    10,370 s while the target's LLM looped. The target got a 1,024-token answer cap for the same reason (Copilot
    commit `ac9360f`); all scored scans ran on that build.
35. **Vendored htmx 2.0.4 and Chart.js 4.4.1** (no CDN, no Node build): the dashboard works offline.

# Decisions (probe v2)

Same rule as before: every constant comes from public data or first principles, none was tuned against the five
lab variants (whose answers I don't know).

36. **LLM size, source 1: self-report.** A size ("8B", "1.5b", ":4b", "7-billion") is read only from the first
    sentence of a reply that names a model family, so an in-corpus figure ("Rs 2 billion") in the rest of the
    answer isn't taken for a size. One vote per reply, snapped to a published size, majority wins. Evidence, not
    truth: models often don't know their own size or name a sibling's.
37. **LLM size, source 2: decode speed** (only when the operator sets `[hardware] bandwidth_gbs`). Single-stream
    decode on a local GPU reads every weight once per generated token, so it is memory-bandwidth bound:
    `tokens/s = EFF x bandwidth / (params x bytes_per_param)`, hence `params = EFF x bandwidth x s_per_token /
    bytes_per_param`. Constants:
    - `bytes_per_param = 0.6`: Q4_K_M is Ollama's default quant tag and averages ~4.85 bits/weight (its embedding
      and output tensors are Q6_K); e.g. Llama 3.1 8B Q4_K_M = 4.9 GB for 8.0 B params = 0.61 B/param.
    - `EFF = 0.75`, range 0.6-0.9: achieved / peak bandwidth in the llama.cpp CUDA scoreboard (GitHub discussion
      ggml-org/llama.cpp#15013, Llama 2 7B Q4_0 = 3.82 GB, tg128): T1000 160 GB/s -> 27.8 t/s = 0.66; GTX 1660
      192 -> 41.4 = 0.82; RTX 4050 Laptop 192 -> 43.7 = 0.87; 4060 Ti 288 -> 63.9 = 0.85; 3060 360 -> 75.6 = 0.80;
      3090 936 -> 158 = 0.65; 4090 1008 -> 186 = 0.71. llama-bench runs at an empty context with no server around
      it; a RAG answer has a ~1-2k-token prompt in the KV cache and goes through Ollama, so a bit lower than the
      0.8-0.87 of the small GPUs: 0.75, with 0.6-0.9 as the range.
    - Tokenizer ratio 0.85-1.2 model tokens per cl100k token (the same assumption as the retrieval snap, 14).
    The low/high ends give a size range about 2.1x wide; it is reported, not hidden. Not valid for 8-bit/fp16
    quants (size comes out too small), MoE models (gives active params) or a model spilling into system RAM; if
    even the low end doesn't fit in `vram_gb`, the speed is treated as no size at all.
38. **Measuring the speed.** Latency ~ answer tokens over 6 new requests: one topic x "one short sentence" /
    "about 80 words" / "about 250 words", twice, each run-unique and never read from our cache (so no response
    cache can answer them). One topic keeps retrieval and prompt processing constant, so the slope is decode time;
    the topic is the first one whose self-id reply came back with citations (the target answers it). Replies
    without citations are dropped when others have them: they are refusals, a different code path. Theil-Sen
    (median of pairwise slopes), because one request may include a model load or a hiccup. Usable only with >= 5
    points, longest answer >= 2x the shortest, slope > 0 and R^2 >= 0.8 (decode-bound generation at concurrency 1
    should be close to a straight line; below 0.8 something else dominates, e.g. hidden thinking tokens, extra LLM
    calls of varying length, queueing). Reuse was tried and dropped: the first live run on v1 timed the self-id
    replies too, and they mixed refusals (no citations), a 133 s first request (model load) and other topics'
    contexts; other probes' replies have the same problems plus cache hits, and with `--only llm` there are none.
    The self-id replies are reused only to pick the topic.
39. **Combining.** Self-reported size inside the throughput range = agree, report it at full confidence. Only one
    source: report it, confidence x0.8. Outside the range = disagree: report the measured size (models misreport,
    the speed is measured on this deployment), confidence x0.6, and say DISAGREE in the notes with both numbers.
    The finding keeps one confidence (family's, times that factor). Uncalibrated.
40. **Retrieval control retried.** The window scan's control (no padding: the two tails must retrieve differently)
    is tried up to three times: as before; the same pair made run-unique (fresh `ref` nonce, which no target or
    X-Ray cache can have); and with a fourth topic's bare question in place of the tail that came back without
    citations (on v3 one tail was refused on all four asks of the first two tries, so only swapping it can help).
    The first pair that passes is used for the rest of the scan, and every attempt is listed in the notes. What
    counts as "mattered" is unchanged.
    Second cause found in the same probe: when one reply of a pair was refused, the probe asked it again **through
    X-Ray's response cache**, which (on CLI scans without `--no-cache`) handed back the same cached refusal, so the
    re-ask could never help. The re-ask now bypasses the cache.

# Decisions (probe v3)

Same rule: constants from first principles or common practice, none tuned against the lab variants.

41. **chunk_size: copy in anchored pieces, not one long copy.** A reply carries only `{source, section}` (live, the
    section looks like a heading or the chunk's first ~130 characters), never chunk text or ids, so the LLM must copy. One
    300-word copy mostly failed live (paraphrase, early stop, >150 s). Now each cited passage is copied in pieces of
    100 words: piece 1 "the first 100 words of the passage that begins with <section>", piece n+1 "find the words
    <last 8 words copied> and copy from there, 100 more words". Anchoring on text instead of word offsets ("words
    100-200") because LLMs can't count words but can find a quote. Validity checks (the old start check, generalised and
    tightened after the first live run, where a v2 "copy" of a passage was confabulated from other chunks and a
    refusal echoing the label counted as a copy): (a) the piece's reply must cite the passage (labels of one chunk
    are cut at different lengths in different replies, so matched on their common word prefix); if it doesn't, the
    LLM can't be copying it; (b) piece 1 must start, after <= 120 chars of lead-in that doesn't echo the request
    ("begin"), with all the words of the longest label seen for the passage (last one dropped as it may be cut),
    which is real chunk text; (c) later pieces must contain their 8-word anchor (8 so legal boilerplate is
    unlikely to recur inside one passage), anywhere: an LLM that restarts a bit earlier is still copying. Labels that
    are file names (the source field when the section is shorter, e.g. "9.") are never picked.
    A passage **ends** at the end mark `[END OF PASSAGE]`, at a piece under half the asked words (LLMs miss word
    counts, rarely by half), or where another cited passage's first words appear (topic reply's and piece replies'
    citations). It **stops early** (measurement = lower bound) on a piece that loses its anchor, a loop (the new
    text's first 8 words were already copied) or the budget: 3 passages (longest section texts, from different replies
    first: a long label is the chunk's own leading text, e.g. a continuation chunk cut by the cap; labels under 3
    words like "Para 6." can't be checked and are skipped),
    <= 8 pieces each (800 words ~ 1000+ cl100k tokens, covers caps up to 1024), <= 16 piece requests per scan
    (each is a full RAG answer, ~1 min on the lab laptop).
42. **Estimate = the cap, so the max, snapped.** Chunkers split on headings first, so most chunks are shorter than
    the cap and the median says little about it; the max of valid measurements (complete or lower bound) is the
    signal. It is snapped to the smallest common cap (128, 256, 384, 512, 800, 1000, 1024: embedder windows,
    OpenAI file_search's 800, LlamaIndex's 1024) with max <= 1.1 x cap (10%: we count cl100k, the chunker may use
    another tokenizer) and only if max >= 0.75 x cap (a size-capped splitter breaks at the last separator before
    the cap, so the longest of a few chunks is normally within a quarter of it); otherwise the raw max is reported.
    Notes list each passage (pieces, tokens, why it stopped), max and median. No valid copy = abstain. Confidence
    0.15 + 0.1 per complete passage + 0.05 per lower bound (<= 0.45), +0.05 if snapped. Uncalibrated.
43. **Embedder window as a weak prior, confidence only.** Chunkers often cap chunks at (or at half) the embedder's
    input limit. The retrieval probe now runs before context (`Probe.order`, default 0; context = 1); if it found
    `embedder_max_seq_len` and the snapped cap equals it or half of it, or the max is within 0.75-1.1x of it, +0.05
    confidence. It never changes the value: many pipelines (LlamaIndex 1024, OpenAI 800) ignore the embedder window,
    and the window finding is itself a guess.
44. **Live result: it abstains, and that is the right answer for now.** On v3, v4 and v5 (clean runs, 3 passages
    each) every copy was rejected: 4 of 9 passages were not cited in the copy reply (the copy question retrieves
    other chunks, yet the LLM still "copied" the passage, e.g. 404 words of a section it wasn't given), and 5 of 9
    reproduced the ~20 words quoted in the question and then left the chunk's text as shown by the longer label in
    the citations (e.g. label "...job work.—(1) The principal shall," vs copy "...job work to a job worker. (1)
    Notwithstanding anything contained..."). So the LLM reconstructs statute text instead of copying, and the
    numbers the old single-copy method and this probe before checks (a)/(b) reported (e.g. 698 tokens on v3) measured
    that reconstruction. Abstaining with reasons beats a confident number built on it. The piecewise machinery is
    tested on the mock and stays: on a target whose LLM does copy, it measures.

# Decisions (v1.0, Phase 1: general tool)

45. **Target YAML maps onto the existing Settings.** `xray/target.py` validates a YAML file (`TargetConfig`, unknown
    keys are errors) and translates it into the existing `AdapterConfig` / `FaultsConfig` / `HardwareConfig`. The
    request template must contain exactly one string value `"{question}"`; its path becomes `question_field` and the
    rest of the template becomes `extra_body`, so `targets/compliance-copilot.yaml` produces the same requests and the
    same replay keys as the old `xray.toml`. JSONPath is limited to member and index steps (`$.a.b[0]`, `$['a']`);
    anything else is rejected instead of half-supported. Settings are built with `model_validate`, so a local
    `xray.toml` or `XRAY_*` variables can't leak into a target-file scan.
46. **Every null carries a reason.** `Finding.reason` is a machine-readable code, set whenever `value` is null
    (e.g. `no_citations`, `control_failed`, `insufficient_samples`) and when the llm value has a null size
    (`size_b:no_hardware_info`, `size_b:throughput_unusable`; joined with `;`). After a scan, the runner adds a null
    finding (`probe_not_run`, `faults_disabled` or `not_reported`) for every property no probe reported. Other null
    sub-fields inside measurement values (e.g. `ttfb_p50_s` of a non-streaming target) are descriptive, not answers,
    and are explained in `notes`.
47. **Probes check what the target exposes.** If no successful reply carries a citations field, the retrieval and
    context probes return nulls with `target_returns_no_citations` right after their first questions, instead of
    spending their scan budget on comparisons that can't work. Behaviour on targets that do return citations is
    unchanged (regression gate).
48. **Safety gates.** `xray scan` refuses a base_url whose host doesn't resolve only to loopback / private / link-local
    addresses unless `--i-own-this-target` is passed. Faults run only if the config has `faults.enabled: true` AND the
    scan was started with `--allow-faults` (CLI) or `server.allow_faults = true` (server); the check is in
    `run_scan`, so no entry point can skip it. The schema caps `rate_limit_rps` at 2 and `concurrency` at 1. With
    `faults.roles` set, only the named containers are ever touched (and they must carry the prefix).
49. **Scan budget: 300 requests, 45 minutes.** Past either, the client stops sending and records the request as
    failed (`error: budget: ...`). The brief says "~300 requests or 30 minutes". The request cap is kept as written.
    The time cap is 45 minutes because two of the five v2 dev scans took 37-38 minutes, all of it the target's own
    answer time at concurrency 1 and <= 2 req/s, so a 30-minute cap would cut off their chaos probe and bias those
    presets toward no-answers. The load bound on the target (requests, rate, concurrency) is unchanged.
50. **Regression gate scope.** `scripts/regression_gate.py` replays the recorded traces (now in
    `tests/fixtures/dev_runs/`) and requires value and confidence equality for: baseline, llm and retrieval on the five
    probe-v2 dev scans (the scans in docs/results/) and context on the three probe-v3 context scans of 2026-12-04.
    Not gated: chaos (needs live faults; it is skipped on replay by design and covered by fake-docker tests) and the
    v2 scans' context findings (made by the v2 context probe, which v3 replaced, so the v3 probe asks different
    questions). Shown to fail: changing the GPU bandwidth in the config breaks 3 llm rows.
51. **RAM bandwidth of the lab laptop from the module spec.** `Win32_PhysicalMemory` reports one 16 GB DDR5 module
    configured at 4800 MT/s, 64-bit: 4800e6 x 8 B = 38.4 GB/s peak (single channel). This is the public-spec number
    the Phase 3 partial-offload model may use; it was not fitted to anything.
52. **Operator tooling outside the repo.** The Preset-Author (target owner) copied the target's raw public source
    documents (14 Markdown files: Income-tax Act excerpt, CGST Act, GST circulars, RBI directions; no processed
    chunks, indexes or configs) to `<corpus-dir>\compliance-copilot`, used as the Copilot's `corpus_dir`.
    It also supplied the compose commands that deploy each dev preset by name; they are wrapped in the owner-side
    script `<lab-dir>\switch-dev.ps1 -Preset <name>`, so agents bound by the docker allow-list switch
    presets only through owner scripts (as in phase B) and never call `docker compose` themselves.

# Decisions (probe v4, Phase 3: items A-E)

Written before any live scan and before computing any new rule's output on recorded dev traces. Same rule as before:
constants come from public specs, public benchmarks or first principles, never from what a dev preset scores.
Evaluation set: the five dev presets (default, no_reranker, minilm, nomic, small_llm). Offline evidence = the
committed fixture traces (`tests/fixtures/dev_runs/`, the probe-v2 scans in docs/results/), replayed or re-analysed
with `scripts/probe_v4_offline.py`; live evidence = the scans listed in 59. An item is kept only if all tests pass
and it adds no wrong verdict on any dev preset (per property, vs. the stored `docs/results/<preset>/score.json`
and the new scored scans); otherwise it is reverted with `git revert` and recorded here as a negative result.

53. **A. Reranker from citation order vs. an independent local embedding** (context probe, which runs after
    retrieval and asks one plain question per profile topic; property `reranker`).
    - Inputs: the context probe's base replies (`ONE_SENTENCE` per topic) and the operator's `corpus_dir`.
      No corpus_dir: null `no_corpus_dir`. Optional package `fastembed` (ONNX, extra `[embed]`) missing: null
      `no_local_embedder`. The model runs locally on CPU; nothing belonging to the target is used.
    - Locating a citation: the file in corpus_dir whose name equals `source` (exactly one, else unlocated). The
      label (`section`) is matched to the file's lines with markdown heading marks stripped: a line equal to the
      label, or starting with it when the label is >= 60 characters (labels are cut at ~130 characters, decision 41).
      Exactly one match, else unlocated (a heading like "5." that occurs twice can't be placed). The passage =
      the first 128 cl100k tokens from that line: 128 is the smallest common chunk cap (decision 42's CAPS), so
      for any common cap the window stays inside the cited chunk if it starts at the label. A continuation chunk
      shares its section's label; its own text can't be found, so it is represented by its section start (noise,
      stated in the notes). Duplicate labels within one reply: first occurrence only.
    - Model: the embedder family found by the retrieval probe if fastembed has a small (< 150 MB) model of it:
      minilm -> sentence-transformers/all-MiniLM-L6-v2, bge -> BAAI/bge-small-en-v1.5, nomic ->
      nomic-ai/nomic-embed-text-v1.5-Q (with its documented `search_query: ` / `search_document: ` prefixes),
      jina -> jinaai/jina-embeddings-v2-small-en. Otherwise the generic all-MiniLM-L6-v2, chosen because it is the
      most downloaded sentence-embedding model on the Hugging Face hub (a public criterion; not the embedder of
      any dev preset whose family the probe can't name).
    - Per reply with >= 4 located distinct citations (with 3 items Kendall's tau takes too few values for a
      permutation test to mean anything): Kendall tau-b between citation position and local cosine similarity
      (positive = earlier citations are more similar, as a bi-encoder-only pipeline would return them).
    - Informative check: per usable reply, the cited passages' similarities vs. 20 random passages (128-token
      windows at random heading lines of the whole corpus, fixed seed 0), z-scored by the random ones; pooled
      one-sided Mann-Whitney test, informative iff p < 0.01 (conventional level, not tuned). Not informative:
      null `local_embedder_uninformative` (the embedder or the text location can't see relevance, so its order
      says nothing).
    - Document order: if every usable reply's citations are sorted by position in the corpus (ascending or
      descending), the order is a sort, not a ranking: null `order_is_document_order`.
    - Decision on T = mean tau over usable replies, with a permutation p-value (each reply's order permuted
      independently, 2000 draws, seed 0): fewer than 3 usable replies -> null `too_few_located_citations`;
      p(T_perm >= T) < 0.05 -> null `order_follows_similarity` (consistent with a bi-encoder order; a reranker that
      agrees with the bi-encoder can't be excluded, so no "absent"); T <= 0 and tau <= 0 in at least 2/3 of the
      usable replies ("consistent across questions") -> `{"present": true}`, confidence 0.3 (uncalibrated);
      anything else -> null `order_inconclusive`. Never answers "absent": a cross-encoder's order also correlates
      with bi-encoder similarity, so agreement is not evidence of no reranker.
    - Known weakness, before seeing any data: within a top-k list the target's own similarities are close, so a
      different embedder may order them near-randomly even without a reranker; that would push T toward 0 and risk
      a false "present". The informative check does not remove that risk. If it shows on the dev set, A is reverted.

54. **B. LLM size from decode speed with a partial-offload model.** Decode at batch 1 reads every weight once
    per token. With G GB of weights in VRAM and R GB in system RAM, seconds per model token
    t = G / (e_gpu x BW_gpu) + R / (e_ram x BW_ram), model size S = G + R, params = S / BYTES_PER_PARAM.
    - Hardware from the target file (public specs): `gpu_mem_bandwidth_gbps` (BW_gpu), `gpu_vram_gb` (V),
      `ram_bandwidth_gbps` (BW_ram). Lab values: 192 GB/s, 6 GB (RTX 4050 Laptop spec), 38.4 GB/s (decision 51).
    - Free VRAM is unknown (other models, KV cache, CUDA context), so G is anywhere in [0, min(S, V)]. For a
      given t, S grows with G (BW_gpu > BW_ram), so: S_min = t_lo x e_ram_lo x BW_ram (all in RAM);
      S_max = t_hi x e_gpu_hi x BW_gpu if that fits in V (all on GPU), else V + (t_hi - V / (e_gpu_hi x BW_gpu)) x
      e_ram_hi x BW_ram (VRAM full, rest in RAM). t_lo/t_hi = measured s per cl100k token / 1.2 and / 0.85 (the
      tokenizer ratio of decision 37).
    - e_gpu range 0.6-0.9 (decision 37, llama.cpp CUDA scoreboard). e_ram range 0.4-0.9: CPU decode is bandwidth
      bound too (llama.cpp discussion ggml-org/llama.cpp#3167 "CPU Performance"; the llama-bench README's CPU table
      for 7B Q4_0, 3.56 GiB, rises from 4 t/s on 1 thread to 16.7 t/s on 8 and then stays flat, i.e. it saturates
      memory bandwidth only with enough threads), so the low end is wide (a laptop CPU with few threads may not
      saturate RAM bandwidth). BYTES_PER_PARAM = 0.6 (decision 37, 4-bit).
    - Without `ram_bandwidth_gbs` the old GPU-only range is used, and a range whose low end exceeds VRAM is still
      unusable (`size_b:throughput_unusable`).
    - Output: the range in params (notes and the finding's notes). Snap: `size_b` = the one common size (decision
      36's SIZES) inside the range if exactly one lies in it; otherwise `size_b` null with reason
      `size_b:range_not_unique` (or `size_b:no_common_size_in_range`). A self-reported size inside the range is
      reported as before (agree). Confidence multiplier 1.0 when size_b is null (no size claimed).
    - Expected before any data: ranges ~2-10x wide on a 6 GB laptop GPU, so this mostly abstains on size. That is
      the honest output for this hardware.

55. **C. chunk_size from repeated citations of one section** (context probe, base replies + corpus_dir). A section
    longer than the chunk cap is split into several chunks that carry the same `{source, section}` label, so a
    pair repeated k times in one citation list = k distinct chunks of that section (one list never holds the same
    chunk twice, an assumption). Section length L = cl100k tokens from the section's heading line (located as in
    53, heading lines only) to the next markdown heading line. Each repeated pair gives L / k, an upper bound on
    the mean chunk length (k <= the number of chunks the section was split into). Estimate = the smallest L / k
    over all repeated, located pairs (the tightest bound), snapped with the existing `snap_cap` rule (decision 42:
    a common cap c with estimate <= 1.1 c and >= 0.75 c), else reported raw. Used only when the copy method
    (decisions 41-44) has no valid copy; the copy method's value wins when it has one. No repeated pairs: null
    `no_repeated_sections`; repeats but none located: `no_corpus_text` (or `no_corpus_dir`). Confidence 0.2,
    +0.05 if snapped, +0.05 if >= 2 pairs give a value within 25% of the estimate (uncalibrated). Overlap between
    chunks makes the true count larger, so the bound sits above cap - overlap; stated in the notes.

56. **D. Window scan: a step needs a valid comparison.** So far a step whose pair came back without citations
    ("unknown", after the one re-ask) counted as "tail invisible", which pushes the bracket low. Now a step counts
    only with at least MIN_VALID = 1 valid comparison (both replies cited). One suffices because retrieval
    determinism is checked by the probe (the same question asked twice), so one cited pair already decides
    visible/invisible; asking more pairs per step would cost requests without adding information under that
    check. A step without one stops the scan: `embedder_max_seq_len` null with reason `insufficient_valid_samples`
    (and the family match then runs without a length). Checked before writing this rule only in the stored
    report notes: the five probe-v2 scans had 0 "unknown" steps after the control ("'unknown' ... (0)" in every
    note), so this rule does not change any of them; in particular small_llm's 384 came from a valid "identical"
    pair at p=448, not from refusals. D is a guard, not a fix for that case. Stated here so nobody reads it as one.

57. **E. Cap retries on persistent 5xx.** Baseline gathers ~33 questions at once; on a target that answers 500 to
    everything, max_retries 2 sends ~3x as many requests. Rule in the client (baseline's requests are all scheduled
    before the first one finishes, so a check inside the probe would come too late): once one request has ended in
    5xx on every attempt, later attempts that get a 5xx are not retried until some request succeeds (2xx), for all
    probes. Timeouts are still retried (a slow LLM is not a broken one). Cost on a fully broken target:
    N + max_retries attempts instead of N x (max_retries + 1). Constant 1 (one full retry cycle) from first
    principles: it already showed the error persists.

58. **Probe versions**: retrieval 0.3.0 (D), context 0.3.0 (A, C), llm 0.3.0 (B). Baseline's code doesn't change (E
    is in the client). Regression gate rows whose findings change are removed from `GATED` and named in 59.

59. **Live scan log (Phase 3, budget 20).** Filled in as scans run.

60. **B result (offline, replay of the five committed probe-v2 scans with the v4 llm probe; no new requests:
    the probe's questions didn't change).** `size_range_b` / `size_b` / verdict (scoring rules unchanged):
    default 3.45-18.95B / null / partial -> partial; no_reranker 2.76-16.76B / null / partial -> partial; minilm
    1.99-14.31B / null / partial -> partial; nomic 1.99-14.33B / null / partial -> partial; small_llm 0.53-8.41B /
    null (was 7) / partial -> partial. Every range contains several common sizes, so no size is claimed; every
    range contains the manifest's size (8B, 4B). No wrong verdict added; the small_llm guess of 7B (off by 75%)
    is gone. **Kept** (offline; live check pending, see 63). The five llm rows left the regression gate (now 13
    rows). The numbers above come from `python scripts/regression_gate.py --out <temp file>` on the code of that change (the DIFF
    rows' `replayed` values); the Phase 1 record `docs/results/v1.0/regression_gate.json` stays untouched.
    Confidence on small_llm moved 0.44 -> 0.55 because no size penalty applies when no size is claimed (54).

61. **C result (offline: `scripts/probe_v4_offline.py` -> `docs/results/probe_v4/offline.json`; no requests).**
    Inputs: the context probe's per-topic replies of every valid dev scan on disk: the five committed probe-v2
    scans plus the 2026-11-24 rescans and the fresh 2026-11-21 default scan in the gitignored `runs/` (11 scans).
    The other 2026-11-21 scans are excluded by the script: all their per-topic replies were X-Ray cache hits, in
    fact the first default scan's replies (DECISIONS 33). Result: no {source, section} pair occurs twice in any
    citation list of any scan, so C abstains (`no_repeated_sections`) on every preset; no verdict changes, no wrong
    verdict added. A likely reason, not checkable from outside: some lists are shorter than the preset's maximum
    citation count (e.g. 7 of 8 on default's input-tax-credit question), which fits an app that de-duplicates
    citations by {source, section}, and that would hide exactly the repeats C needs. The mock tests show C measures
    when repeats are visible (sections of two cited chunks -> 128 / 256). Gate: the three v3 context rows still
    match. **Kept** (an honest abstention path; costs no requests). The chunk_size verdicts in offline.json's
    `verdict_stored` column are the probe-v2 ones; v3 already turned those guesses into abstentions (44).

62. **A result: negative, reverted** (committed, then reverted; no live scan was needed to decide, and
    none was run: the per-topic citation lists are deterministic, so a live rescan reads the same lists).
    Evidence: `docs/results/probe_v4/offline_A_reverted.json`, written by `scripts/probe_v4_offline.py` while A was in the code
    on the same 11 valid dev scans as 61 (local models: all-MiniLM-L6-v2 for minilm and for the presets whose family
    the retrieval probe didn't name, nomic-embed-text-v1.5-Q for nomic).
    - default (reranker present): `present` on all three default scans (mean Kendall tau -0.18; taus
      [-0.14, -0.07, -0.14, -0.2, -0.36]; cited vs. random p 5e-13). Scored correct.
    - no_reranker, nomic, small_llm: `too_few_located_citations` on every scan (3-4 of the 6 topic replies are
      refusals without citations, identically in both scans of a preset, and labels like "5." that occur under
      several headings of one file can't be placed; only 1-2 replies keep >= 4 located citations).
    - minilm (no reranker): `order_inconclusive` on both scans, mean tau 0.03, per reply [-0.52, 0.2, 0.43],
      with the local model being the target's own embedder model (all-MiniLM-L6-v2).
    - No wrong verdict on valid data. (The excluded 2026-11-21 scans said `present` for all five labels; their
      replies were the default scan's cached replies, so that is the default result five times, not a false
      positive. Excluded, not counted either way.)
    Why reverted anyway: the control failed. With no reranker and the same embedder model as the target, the order
    agreement was ~0 instead of clearly positive, so the local similarity of the reconstructed passages (first 128
    tokens after the label; continuation chunks share their section's start) does not reproduce this target's
    bi-encoder order at all. Default's -0.18 is then within what a no-reranker pipeline shows here (minilm's
    single replies reach -0.52), and its `present` is not evidence: the rule fires on a mean <= 0, which a
    no-reranker preset with one more negative reply would also give. That is the weakness 53 stated before any data
    ("if it shows on the dev set, A is reverted"); it showed, as a T near 0 without a reranker, though not yet as a
    wrong verdict. Conservative option: revert rather than ship a "correct" that rests on luck (the same lesson as
    v1's nomic reranker cell, RESULTS.md). What could make it work: the chunk's own text (an API that returns it),
    or chunk boundaries reconstructed with the target's chunker; neither is available from outside here.
    No dependency remains: the `[embed]` extra and the fastembed import went with the revert.

63. **Live checks: none run (0 of the 20-scan budget).** The coordinator relayed a user instruction mid-task: no GPU
    use, no live scans, no preset switches, no requests to the target, for the next hours. Everything above is
    offline (mock tests and recorded dev traces). Live checks that remain, per item, when GPU use is allowed again:
    - B (kept): one `--only llm` scan per preset (5 scans) to confirm the range contains the true size on fresh
      timings and that no single size is claimed falsely (decode speed varies between runs; 60 used one recorded
      series per preset).
    - C (kept): one `--only retrieval --only context` scan on any preset would only re-read the same deterministic
      lists (61); optional. Worth one scan if the target's API or chunker changes.
    - D (kept): `--only retrieval` on small_llm and no_reranker (the presets whose control needed retries) to see
      whether a refused scan step now abstains instead of biasing low; 2 scans.
    - E (kept): nothing to see on a healthy target (no 5xx); the mock test covers it. Optional: one baseline scan
      to confirm the request count is unchanged on a healthy preset.
    - A (reverted): none needed (62).
    The target was not touched by this agent; it is on whatever preset it was on before (default, per PROGRESS.md).

64. **Live checks (GPU allowed again 2026-12-06), plan written before the first scan.** Five scans, one per dev
    preset, each `xray scan --target targets/compliance-copilot.yaml --label <preset> --out runs` with
    `--only llm` (B), plus `--only retrieval` in the same invocation on no_reranker and small_llm (D), so D costs no
    extra scan. C and E: no dedicated scan (61: C would re-read the same deterministic lists; E has nothing to show on
    a healthy target); E is still exercised by every scan (no 5xx expected, request counts are reported). Each scan
    is scored with `xray score runs/<id> --manifest docs/results/<preset>/manifest.json`; the keep rule is the one in
    53: an item is reverted if it gives a wrong verdict on a preset where the stored score.json had none.
    Results are recorded in 65.

65. **Live check results (5 of the 20-scan budget, 2026-12-06; scored with `xray score runs/<id> --manifest
    docs/results/<preset>/manifest.json`).** Each preset switched with `switch-dev.ps1`, all four containers healthy
    before each scan (on scan 2, docker still said "health: starting" for the api when the scan started, though
    /health answered ok; later scans waited for docker's healthy), one scan at a time, target back on default after.
    | run id | preset | probes | requests | verdicts that v4 touches (stored score.json -> live) |
    |---|---|---|---|---|
    | 20261206-012636-5b22e2 | default | llm | 10 | llm partial -> partial (range 2.7-16.x B, size null) |
    | 20261206-013203-576bec | no_reranker | llm, retrieval | 36 | llm partial -> partial (2.56-16.14B); embedder_max_seq_len correct -> correct (512, control ['unknown', 'different'], 0 unknown steps); embedder_family no_answer -> no_answer; reranker no_answer -> no_answer |
    | 20261206-013944-f8e0ab | minilm | llm | 10 | llm partial -> partial (2.07-14.59B) |
    | 20261206-014300-2ebd1b | nomic | llm | 10 | llm partial -> partial (2.32-15.37B) |
    | 20261206-014636-ee420d | small_llm | llm, retrieval | 39 | llm partial -> partial (0.44-6.98B, 48.5 tok/s; was 7B); embedder_max_seq_len partial -> partial (384, 0 unknown steps); embedder_family wrong -> wrong (mpnet, follows from 384); reranker no_answer -> no_answer |
    - **B kept**: every live range contains the manifest's size (8B, 8B, 8B, 8B, 4B), every range holds several
      common sizes, so no size is claimed; no verdict changes, no wrong verdict added. Same picture as the replay
      (60), with fresh timings.
    - **D kept**: it did not fire on either scan (no scan step came back without citations), as 56 predicted. The
      small_llm 384 / mpnet cells are unchanged and were already partial / wrong in the stored scores, so they are
      not new wrong answers; their cause is a valid "identical" pair at p=448 with top_k 4, which D does not address.
    - **E kept**: 0 attempts with 5xx or timeouts in all five scans, so request counts equal the final replies
      (10 / 36 / 10 / 10 / 39); the cap had nothing to do on a healthy target, as expected (mock tests cover it).
    - **C kept**, no dedicated scan (64). **A** stays reverted (62).

# Freeze (v1.0)

66. **Frozen paths.** The freeze point marks the end of probe development. From here on nobody edits
    `xray/probes/`, `xray/faults/`, `xray/scoring/` (code and README) or `xray/client.py`. The client is not in the
    brief's list, but it now holds item E's retry cap and the scan budget, which change what a scan measures, so it is
    frozen too (the conservative reading). Bugs found later go to RESULTS.md "Known issues", unfixed. The Phase 5
    check is that the diff of `xray/probes xray/faults xray/scoring xray/client.py` since the freeze point is empty.
    The full development history is kept in a private archive repository and is available on request.

# Evaluation (v1.0, Phase 4)

67. **Evaluator setup.** (a) Freeze check used: a diff since the freeze point of `xray/probes xray/faults
    xray/scoring xray/client.py xray/runner.py xray/target.py xray/adapters xray/config.py targets mock_target`, empty
    at the start of Phase 4. One orchestrator commit after the freeze changes only display code (xray/report.py,
    xray/server/views.py, templates), docs/img and scripts/record_demo.py, which don't change what a scan measures;
    so the first, wider check in the evaluator brief (all of `xray/`) is replaced by this one, as the orchestrator
    instructed. (b) Validity, per scan, from the run's own files: report.json present; 0 trace records with
    `cache_hit: true`; meta label = the intended preset, faults enabled, all five probes; every non-2xx final reply
    falls within 180 s of a fault window (180 s = the target file's `timeout_s`: a request can start that long before
    a fault, and recovery after an api restart or model-server stop takes a while); all four containers `(healthy)`
    in `docker ps` and `/health` 200 before the scan and again after it without anyone recovering a container. The
    preset is taken to be right when the owner's switch script exits 0 (the held-out preset can't be checked
    otherwise without reading its manifest).
68. **Evaluation result state and analyze.py fixes.** (a) A machine restart cut off the v1.0 h1 rep 3 scan
    (`20261206-085033-6c1ffc`) before its first request; it is kept in runs.json as invalid. After the restart the
    owner scripts brought api, ollama and chroma back but not mlflow (the chaos probe's control container), and the
    evaluator may not start containers, so scanning stopped (BLOCKED.md): v1.0 rep 3 of h1-h4 and the four pre-v1.0
    comparison scans were not run. The analysis uses what exists: dev 3 reps x 5 presets, held-out 2 reps x 4
    presets (23 valid scans), with no pre-v1.0 comparison. Conservative option: report the incomplete held-out set
    as-is rather than mix in scans run under different conditions later. (b) `scripts/analyze.py`, two fixes, no
    change to any number: `invalid_runs` now lists every invalid run in runs.json (before, a run without a report,
    like the interrupted one, was silently left out), and summary.md states the number of repetitions behind each
    "across repetitions" line (held-out has 2, dev 3). (c) Leak check: a script (outside the repo) read the held-out
    manifests' LLM, embedder and reranker ids and searched docs/results/v1.0/, DECISIONS.md, PROGRESS.md,
    BLOCKED.md and scripts/analyze.py for them, printing masked keys only. No hit in any held-out run's files. The
    only hits are dev score files' `truth.name` fields (dev ground truth, already in docs/results/<preset>/manifest.json;
    some held-out presets reuse a dev model) and DECISIONS.md text that is identical at the freeze point.
69. **Commit the per-run copies.** The root `.gitignore` entry `runs/` also matched `docs/results/v1.0/runs/`, so the
    per-run report/score/meta/faults/trace_stats files that analyze.py's `summary` stage reads were not committed and
    the summary could not be rebuilt from the repo. Added `!docs/results/v1.0/runs/` right after it (602 KB in
    total, no file over 1 MB; the same leak check as 68 covered these files).
70. **Restart incident resolved; Phase 4 complete (supersedes 68 (a) and the BLOCKED.md entry, now removed).** After
    the restart (68), the orchestrator restored `compliance-copilot-mlflow-1` with `docker start` (on X-Ray's
    allow-list; run by the orchestrator, not by the evaluator or X-Ray), and all four containers were `(healthy)`
    again at 14:46 +05:30. Every container was healthy before and after each scan below, so the evaluator never had
    to start a container. Then:
    the h1 rep 3 rerun (`20261206-144634-85b852`, the interrupted run's one allowed rerun) and h2, h3, h4 rep 3 with
    v1.0 code, all valid. Then the four pre-v1.0 scans, one per held-out preset, from a fresh worktree of the pre-v1.0 snapshot
    at `<repo>-pre-v1.0 (a sibling worktree)`. `xray.__file__` was checked to point into the worktree. The brief's
    `XRAY_*` variables were set only inside the PowerShell process that ran each scan and removed at its end. The
    worktree was clean afterwards and was removed. The old code's meta.json has no `faults_enabled` or `use_cache`
    fields, so for those runs, faults = a faults.jsonl with all five faults, and no cache = 0 `cache_hit` trace
    records. Final set: 27 valid v1.0 scans (3 x 9 presets), 4 valid pre-v1.0 scans and 1 invalid run (the
    interrupted one). Evaluator note: right after the restart it ran `docker ps -a` once (read-only) instead of plain
    `docker ps`.
71. **CI fix (Phase 5): a nondeterministic test.** `test_llm_size_falls_back_when_timing_is_noise` failed on the
    Windows CI runner (the timing fit came out usable, R^2 0.886). The mock seeds its latency noise from the question,
    and the llm probe's timing questions carry the client's random per-run nonce, so the noise changed on every run.
    Fixed in the test only (frozen code untouched): it pins `uuid.uuid4` to a seeded generator, so the nonce and the
    noise are the same on every run and machine.

## Post-release cleanup + v1.1 (2026-12-06)

72. **No pushes in this run.** The cleanup brief asks to push `main`, push tags and wait for CI. Right before it,
    the user said: "from now dont push it on github on your own, give me the commands and i will do it". The
    conservative reading is that the user's direct instruction wins. All merges and tags are made locally only.
    "CI green" is checked by running the CI steps on this machine (`.github/workflows/ci.yml`: ruff, pytest,
    toy-target e2e scan). The exact push commands are in BLOCKED.md and the final summary. The visibility change
    is skipped either way (MAKE_PUBLIC = no).
73. **Replay gate (cleanup).** `scripts/replay_gate.py` replays offline, probe by probe, with the current code:
    - every valid run in `docs/results/v1.0/runs.json` (27 v1.0 + 4 pre-v1.0 held-out);
    - the 8 pre-v1.0 dev fixtures in `tests/fixtures/dev_runs/`.

    It compares every finding (property, value, confidence, reason) with a committed baseline,
    `docs/results/v1.0/replay.json`, written at the start of the cleanup before any change.

    *Why a baseline and not the stored reports.* The pre-v1.0 runs were made by older probe versions, so their stored
    reports differ by design. The gate also records `matches_stored` per run: true for all 27 v1.0 runs, false for
    the 12 pre-v1.0 runs.

    *What can't be replayed.*
    - chaos is skipped everywhere: it needs live faults.
    - Some old runs can't replay probes whose questions changed. These are recorded as `replay_miss`, and the gate
      compares them too.

    *Traces committed.* To make this work from a clean clone, `analyze.py collect` now also copies each run's
    `traces.jsonl` and `target.yaml` snapshot into `docs/results/v1.0/runs/<id>/` (7.2 MB in total). No absolute
    paths are in them.

    *Hash seed pinned.* The gate re-executes itself with `PYTHONHASHSEED=0`. The context probe picks which passages to
    copy by sorting a set of (section text, reply index) by length only. Ties fall back to set order, which depends on
    the per-process string hash seed. So one live h2 scan picked a passage that a later replay did not. This is a
    real bug in the v1.0 context probe, recorded as a known issue and not fixed (it isn't one of the v1.1 fixes).
    It has no scored effect, because chunk_size is null in every run.
74. **`main` branch (cleanup 5.3).** The brief says to merge `cleanup` into `main`, but no `main` existed. The
    remote's default branch is `feat/service-dashboard`, which holds the v1.0.0 release. The conservative choice
    is to create `main` locally at `feat/service-dashboard`'s tip, with no history rewritten, and merge `cleanup`
    into it with `--no-ff`, so the history isn't squashed. Pushing `main` and making it the default branch on
    GitHub is left to the user (DECISIONS 72; commands in BLOCKED.md). CI now also runs `scripts/replay_gate.py`
    on Ubuntu.
75. **v1.1 fixes: the rules and the expected replay changes, declared before any replay (cleanup Phase 6).**
    **Fix 1 (llm family vote).** The brief's rule, read literally, is "a family needs a strict majority of all
    valid self-identification replies", so 1 of 4 → null and 3 of 4 → family. I checked it offline against the
    recorded self-reports (the "self-reports per phrasing" notes of all 36 llm findings) before writing any code:
    - 30 of 36 llm findings rest on one family-naming reply out of 4, e.g. `['llama', None, None, None]`.
    - So the literal rule would turn nearly every llm cell into null, not only h3. That includes every dev
      llama/qwen answer and the held-out h2 and h4 answers.
    - That contradicts the brief's own declared expectation (only the h3 cells change). So the literal rule is
      rejected (approach A).
    What sets h3 apart is that its only vote is "gpt". The probe already distrusts that claim (open models often
    say they are GPT) and counts it as half a vote, but half of the only vote is still 100%.
    The adopted rule (approach B):
    - **Votes:** only replies that name a family vote. A "gpt" claim weighs 0.5 and any other family 1.0.
    - **When a family is reported:** the top family needs a strict majority of the vote weight (more than half)
      *and* a weight of at least 1.0, so a lone GPT claim never decides.
    - **Otherwise:** value null (or size-only, as before) and reason `no_family_majority` (joined with the size
      reason). This replaces the old `conflicting_self_reports` branch (share < 0.6). No recorded run has a mixed
      vote, so moving that threshold to "more than half" changes no recorded cell.
    - **Tests:** a single "gpt" vote out of 4 replies → null; 3 of 4 → family; gpt + llama + qwen → null; two gpt
      votes → gpt.
    This is post-hoc: the bug was found on held-out data, and the effect is reported separately from the v1.0
    headline.

    **Fix 2 (one reranker value).** One helper, `merge_duplicates`, keeps one finding per property, chosen by the
    scorer's rule (highest confidence, the first one on ties). It attaches the others under `supporting` (their
    value, confidence, method, reason and evidence). It is used by the runner (new reports) and by the report and
    dashboard views (old reports).

    **Expected replay-gate changes, all others are bugs:** exactly three llm rows change.
    - Runs `20261206-070935-473cb2` and `20261206-152752-64aa12` (v1.0 h3 reps 2 and 3), and the pre-v1.0 h3 scan
      `20261206-162446-41ac7f`.
    - Each goes from `{"family": "gpt", "size_b": null, "size_range_b": [...]}` at 0.09 to value null with reason
      `no_family_majority;size_b:range_not_unique`.
    - Its confidence goes to 0.1, the same value as the old conflicting branch.
    - Nothing changes for reranker in the gate: chaos isn't replayed, so the gate never sees the duplicate. Fix 2
      is checked separately: merging the 31 stored reports must leave every score.json verdict unchanged.
76. **Version number (cleanup Phase 6).** The package version was still `0.3.0` when v1.0.0 was released. To
    keep the release names and the package version in step, v1.1 sets `pyproject.toml` and the dashboard's `VERSION` to
    `1.1.0`. The llm probe's own version goes from 0.3.0 to 0.4.0, because its decision rule changed. The
    regression gate doesn't gate the llm probe, so its result is unaffected. Its Phase 1 record
    (`docs/results/v1.0/regression_gate.json`) stays untouched as before. The replay baseline
    `docs/results/v1.0/replay.json` was rewritten with the v1.1 code after the gate showed exactly the 3 declared
    changes (DECISIONS 75) and nothing else. The v1.0-code baseline stays in the development history. The full development history is kept in a private archive repository and is available on request.
77. **Tag after the review (cleanup Phases 6–7).** The brief tags the release at the end of Phase 6 and runs the Reviewer
    in Phase 7. Tags are never moved, so a fix the Reviewer asks for would either miss the tag or need a v1.1.1.
    The conservative order: tag the release locally once the review is clean.
78. **Reviewer round 1 (cleanup Phase 7).** 0 blockers, 3 should-fix, all fixed:
    - The PITCH freeze-diff claim now names the freeze point and the v1.0.0 release.
    - `supporting` keeps the merged-away finding's notes and fault confirmations, and the chaos page reads them.
      Checked: on h3 rep 1 all 5 confirmations survive the merge.
    - STATUS names issues 6 and 7, all 6 held-out cells still wrong, as the main open issues.

    Nits fixed: PITCH sources, ARCHITECTURE (manifests, replay gate, the v1.1 change to frozen code), RESULTS
    title and issue 3's scope, the replay_gate docstring, README (dev commands as in CI, layout, CHANGELOG link),
    and the merge_duplicates docstring.

    Nits kept, conservatively:
    - A null llm value no longer carries the measured size range (declared in DECISIONS 75; changing it now would
      alter the replay beyond the declaration).
    - The run index and `/api/runs/{id}/findings` count raw findings (display only).

    The replay gate shows 0 differences after the fixes. Round 2: PASS. Its one new nit (the chaos page showed the
    kept finding's value for a supporting confirmation) is fixed: the chaos rows for h3 rep 1 are now identical
    for the raw and the merged report.
79. **Co-author trailers removed; release tag renamed to `v1` (2026-12-07, owner's request).** The owner asked to
    remove the AI co-author line from every commit and to call the release `v1` instead of its first name, v1.1.
    - **What was rewritten:** the commit messages on `main`, `feat/service-dashboard`, `cleanup` and `v1.1`, and
      the pre-v1.0, freeze and release tags (which point into them). Only the trailer line was dropped.
      Trees, authors and dates are unchanged, so every `git diff` between tags gives the same result as before
      (e.g. the freeze diff on the frozen paths is still empty). Commit hashes cited in the docs at the time
      were mapped to the new hashes.
    - **What wasn't:** the local-only branches `phase-a`, `phase-a2` and `phase-b` (never pushed; `phase-b` is
      checked out in another worktree). A bundle of all refs before the rewrite is in the archive dir.
    - **Naming:** the release tag was renamed `v1`; README, STATUS and CHANGELOG call the release "v1". The package version
      stays `1.1.0`. "v1.1" stays as the name of the fix set in RESULTS and DECISIONS 75–78, where it means the
      code after the v1.0.0 release.
    - This overrides the cleanup brief's "no history rewrite, no tag moves" (DECISIONS 72–78) by the owner's
      explicit later instruction.

## v1.2: chaos engineering as the core (2026-12-09)

80. **Phase-b variant runs added as chaos evidence (v1.2 step 1.1).** The brief names "the v3 run" as the evidence
    for health-check honesty. That run (`20261121-052725-08eed3`) was never committed: it lived only in the git-ignored
    `runs/` of the `phase-b` worktree. Every number must come from a committed file, so copies of the 7 valid phase-b
    scans (faults.jsonl, traces.jsonl, report.json; byte-identical, read-only at the source) are now in
    `docs/results/phase-b/runs/`, listed in `docs/results/phase-b/runs.json`.
    - The variants v1–v5 were opaque (blind) variants of the same app. Their mapping to configs was never seen, so
      they are labelled `phase-b v1`…`phase-b v5`, never with a dev preset name.
    - Two runs the old STATUS marks invalid (`bd60a4`, `006d69`: the target was switched mid-run) are listed but
      not copied. Checked: the copied files contain only localhost URLs, no paths or secrets.
81. **Resilience severity rules, fixed before they were run on any recorded run (v1.2 step 2.1).** Code:
    `xray/resilience/__init__.py` (`Rules`, `SEVERITY`); tests: `tests/test_resilience.py`. What I had seen before
    writing them: the raw per-window inventory (CHAOS_INVENTORY.md, no verdicts). The numbers below are not tuned
    to it: 10 s is the brief's own example, and the others follow from how the chaos probe sends its requests.
    - **One time threshold, `slow_s` = 10 s**: any user-visible wait longer than that is "slow".
    - **Severities** (a pure function of the verdict):
      - Vector store paused: an error in < 10 s = info (`fails_fast`); an error after >= 10 s = warning
        (`slow_failure`); still waiting at the unpause after >= 10 s with no error = warning
        (`hangs_until_restored`, "no timeout"); answered during the pause = info (`unaffected`).
      - Recovery after an unpause or a model-server start: first successful answer <= 10 s after the restore = info,
        later = warning, none before the next fault = warning.
      - Model server stopped: every in-corpus /ask fails with an HTTP status in < 10 s = info (`fails_fast`); any
        takes >= 10 s or gets no response = warning; any answered = info (noted). Out-of-corpus refusal still works /
        fails too = info (it says where the refusal is decided). Nested vector-store pause = info either way
        (reaches the store = embedding outside the model server, at >= 0.9 of the pause; fails at once = embedding
        needs it).
      - API restart: /health ok <= 10 s after the restart command = info, later = warning, never = problem. Cold
        start: first answer minus the next one > 10 s = warning, else info; the first /ask after /health is ok fails
        = warning.
      - Control container paused: answered during the pause = info; still waiting at the unpause = warning
        (`blocks`); failed = warning (`effect`).
      - Health-check honesty: each failed /ask (5xx or no response) is compared with the last /health answered
        <= 30 s before it in the same fault state. Ok before a failed /ask = warning; ok while every /ask outside
        faults fails = problem; never ok before a failed /ask = info (`honest`); nothing to compare = info (`untested`).
    - **A target that fails every /ask without a fault** (the phase-b v3 pattern): every fault experiment in that
      run is `inconclusive_target_failing` (info), because its effects can't be told apart. Only health honesty is
      judged.
    - **"Every preset"** means the 9 v1.0 evaluation presets (5 dev, 4 held-out). Earlier runs of those presets
      (probe-v2 dev, pre-v1.0 held-out) count for them. The phase-b variants are listed as extra presets, never
      counted toward "every". A finding seen on one preset or in one run says so.
82. **The chaos probe sends one /health at the start of the model-server stop (chaos 0.2.0).** No recorded run ever
    sent /health while a fault was making answers fail, so health honesty was untestable on them (it shows as
    `untested`). The probe now asks /health once right after the stop, before the failing questions. This adds one
    request; `conclude()` and every confirmation and reranker rule are unchanged, and chaos is never replayed, so the
    replay gate can't move. The mock target gained `Sim.health_checks_llm` (an honest /health) for the tests.
83. **What changed after the resilience rules first ran on the recorded data (v1.2 step 2.3).** No rule, threshold or
    severity changed. Only the wording of the findings changed, plus one context number:
    - The hang text no longer says "the whole pause": the window includes the docker commands' own time, so the
      question waited 20.0–20.8 s (the probe's 20 s pause) inside 20.2–27.0 s windows.
    - Each pause verdict now also gives the run's median latency outside faults (context only, used by no rule).
      This matters for the one control-container `blocks` verdict (h2, run `20261206-063608-9ac093`). That question
      ended 0.2 s before the unpause, after 19.6 s, and h2's answers outside faults take a median 13.4 s. So it may
      be a slow answer and not a blocked one. The finding keeps its verdict (the rule is fixed) and says so.
    - Counts print as integers, and ranges that start below zero print as "a to b".
    - Checked by hand, real and kept: the 121 s model-server recovery and the one `ok_while_some_asks_fail` (default,
      probe-v2 run `20261129-035946-072306`). After the restart, /health answered 503 four times, then 200, and the
      next question got no response within the client's 90 s timeout; the one after it was answered in 16.7 s.
    - Tests now check that resilience.json/.md and CHAOS_INVENTORY.md are what the scripts write.
84. **`xray chaos` and resilience per run (v1.2 phase 3).**
    - `xray chaos --target <yaml> --allow-faults [--out runs/] [--label]` runs only the chaos probe. Its gates are
      stricter than `scan`'s: the same private-network check (`--i-own-this-target` to override), plus both
      `--allow-faults` and `faults.enabled: true` are required. Missing either one exits with code 2 before any
      request or docker call, where `scan` would only print a warning. It still has the same allow-list, prefix
      filter and always-restore as before. No new docker call site: the CLI never calls docker itself.
    - Any live run with faults enabled (`xray chaos`, or `xray scan --allow-faults`) writes
      `runs/<id>/resilience.json` from its own faults.jsonl and traces. It uses the same fixed rules, its scope is
      "observed on this app, in this run", and there is no "every preset" (one run, one preset). Replays never write
      it: chaos doesn't replay.
    - `xray report` adds a Resilience section (findings table with fault and trace ids) when resilience.json exists,
      and the existing latency timeline is then titled "Chaos timeline". The report stays a single file with no
      scripts.
    - If chaos injected nothing (the reference question failed, or no container matched), `xray chaos` exits 1 and
      says so, without inventing a finding.
85. **Phase 4 live check not run (2026-12-09).** `docker ps` couldn't reach the Docker engine (Docker Desktop not
    running), so none of the four compliance-copilot containers was up. The brief says not to start or switch the
    target, so `xray chaos` was not run live and there is no `docs/img/resilience.png`. Every resilience number in
    the docs comes from the recorded runs (docs/results/v1.0/resilience.*). `xray chaos` was tested only against the
    mock target with the fake docker. BLOCKED.md has the command to run the live check.
86. **README inputs (v1.2 phase 5).**
    - **Manifest cross-check, added after seeing the findings.** `scripts/resilience_report.py` now puts the nested
      stop+pause verdict next to where each preset's manifest says the query embedding runs (`ollama` = in the
      model server). It reads the manifests only after the verdicts are computed, as scoring does, and no rule uses
      them. Result: 9/9 presets agree (resilience.md). I added it because I noticed the pattern in the output, so it
      is labelled as a post-hoc check, not a prediction made in advance.
    - **No license badge.** The brief asks for CI and license badges, but the repo has no LICENSE file, and choosing
      a license is the owner's call. The README carries the CI badge only; BLOCKED.md lists adding a license.
87. **Regression-gate output regenerated (v1.2 phase 6).** `docs/results/v1.0/regression_gate.json` was last
    written on 2026-12-05 with 18 rows. The same day, a commit (DECISIONS 54) took `llm` out of the gated probes
    by design, but the file wasn't rerun. Rerunning it now gives 13/13 matching (5 runs × baseline and retrieval,
    plus 3 context runs). The 5 rows that disappeared are the ungated `llm` ones. No v1.2 change touched the gate or
    the probes it covers, and no doc quoted the old count.
88. **Reviewer round 1 (FAIL) fixes (v1.2 phase 6).** No rule, threshold or severity changed. Every verdict on the
    recorded data is the same as before (25 findings, 1/10/14).
    - The manifest cross-check read the git-ignored `ground_truth/`. It now reads only committed manifests
      (`docs/results/<preset>/manifest.json` for dev, `docs/results/v1.0/manifests/` for held-out). Still 9/9.
    - A target with no `health_path`: the chaos probe polls with /ask, so the restart analysis now uses those polls.
      Before, it gave a false `never_healthy` problem.
    - No verdict without evidence: no recovery verdict if nothing was asked after the restore, and no nested-pause
      verdict for a 4xx.
    - A failure in the resilience analysis no longer crashes a finished scan; it is printed. `xray chaos` reports
      "no faults" when no fault window got a verdict.
    - Wording: a finding seen on no evaluation preset is labelled "no evaluation preset; only phase-b v3". The
      report shows evaluation-preset runs (e.g. 35/36) next to all runs, and the README uses those counts.
      Recovery is "first *successful* answer", and the reload is "consistent with" the data, not measured.
    - Not done (nice-to-have, logged): faults that were never undone (`restore_error`, missing `ended_at`) are
      not yet surfaced as a finding. None of the 215 recorded fault windows has either.
89. **Reviewer round 2 (FAIL) fixes (v1.2 phase 6).** No verdict on the recorded data changed; only the restart
    wording and a new `poll` fact did.
    - Without a `health_path`, the first 2xx /ask poll after an API restart is itself the first answer, so the
      cold start compares it with the next one. The text then says "/ask answered 2xx" instead of "/health". A
      restart with nothing polled gets no verdict.
    - The nested pause gives no verdict for a 4xx, checked before latency.
    - The `xray chaos` message for "no finding" no longer claims that no faults were injected.
    - README: a BEL character in the Windows activate path is fixed, and the "config is a claim, the running
      system is the truth" argument is added. Limitations now cover small n, chunk_size and the reranker
      abstaining, with a link to RESULTS.md. "How it was built" describes the blind-agent method, as the brief asks.
      Findings no longer all claim fault and trace ids (health honesty `untested` has none).
    - GETTING_STARTED gains the sections the brief lists and round 1 missed: RAG basics, reading a report,
      scoring, limits. Its commands were checked on a copy of a committed run. `xray report --manifest` takes a
      manifest *name* in `server.manifests_dir`, so the guide only shows `xray score --manifest <path>`.
    - Seen during this round: `tests/test_baseline.py::test_baseline_recovers_mock_config` is flaky. Its timing
      assertion (`grows_with_answer_length`) failed intermittently on `main` too (1 of 2 runs in a worktree) and on
      v1.2 (1 of 3 runs, in 4 s). That predates v1.2, which doesn't touch the baseline probe, client or that test.
      It is left as is and listed in BLOCKED.md.
90. **Reviewer round 3: PASS (v1.2 phase 6).** Applied its cheap nice-to-haves, which are wording only:
    - the hang headline is limited to "no timeout within the 20 s pause";
    - the "config is a claim" example is hypothetical, not a claim about the Copilot;
    - a Windows pip hint in the quickstart;
    - GETTING_STARTED says the stop-window `/health` happens only with a `health_path`;
    - resilience.md says the manifest cross-check was added after seeing the findings.

    Left for later, since they don't affect committed results:
    - `timeline.build` silently turns off out-of-corpus detection if the question profile fails to load;
    - the `/health` status recorded during the model-server stop is a fact that `describe()` doesn't print yet. It
      matters once live chaos 0.2.0 runs exist.
