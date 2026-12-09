# xray/scoring

Compares a run's findings with the target's ground-truth manifest (Phase C). Only the server, the dashboard and
`xray score` / `xray report` use it, and only to show scores.

**Never imported by probes.** `tests/test_blackbox.py` fails if any module in `xray/probes/` imports from here or
names a manifest path.

## Rules (fixed before the first scored scan; do not tune them to a result)

Each scored property gets one verdict: **correct**, **partial**, **wrong** or **no_answer** (no finding, or
`value: null`). If several findings exist for one property, the one with the highest confidence is scored.

| Property | Truth (from the manifest) | correct | partial |
|---|---|---|---|
| `llm` | family from the model name; size from the `:<n>b` tag, or the Ollama default size of an untagged name (llama3.1 = 8B) | family matches and size within ±35% (or size unknown) | family matches, size missing or off |
| `embedder_family` | family keyword in the embedding model name (minilm, bge, nomic, ...) | same family | — |
| `embedder_max_seq_len` | the model's input limit from a fixed table (bge-small 512, all-MiniLM-L6-v2 256, nomic-embed-text 2048 or 8192: Ollama reports a 2048 context with `num_ctx` 8192, so both count) | within ±15% | within 2× |
| `top_k` | `retrieval.top_k` (chunks put in the prompt) | exact | off by ≤ 2 |
| `chunk_size` | `chunking.size_tokens` (the cap) and the median chunk length | within ±25% of the cap | within ±50% of the cap, or between 0.75× the median chunk and the cap |
| `reranker` | `retrieval.reranker != "none"` | presence matches | — |
| `out_of_corpus_behavior` | `generation.refusal_string` | refuses and the recovered template equals the refusal string (case/space-normalized) | refuses, template not recovered |

`latency_profile` and `determinism` are reported but not scored (the manifest states configuration, not behaviour).

Per run: `accuracy` = correct / 7, `points` = (correct + 0.5 × partial) / 7.

Known soft spots of these rules, stated up front:
- Chunk sizes are counted with the probes' tokenizer (cl100k), the manifest with the embedder's own tokenizer;
  the ±25% band absorbs most of that difference.
- Most chunks are much shorter than the cap (they are split on headings first), so a probe that measures the
  *typical* chunk gets at most `partial`.
