# Toy target

A deliberately tiny RAG service with an API shape unlike the Compliance Copilot, used to test X-Ray's config,
adapter and abstain paths (and in CI). Its pipeline is known, so **its scan results are never reported as accuracy**.

- `POST /v1/query` with `{"input": {"text": "..."}, "options": {"lang": "en"}}` → `{"data": {"reply": "..."}, "meta": {...}}`
- No citations in the reply.
- Retrieval: word-overlap cosine over 10 passages, top 2. "LLM": a stub that quotes the best passage, or refuses
  with a fixed sentence when nothing matches.
- Corpus: excerpts of the U.S. Constitution (public domain).

Run: `python examples/toy_target/app.py` (port 8100), then `xray scan --target examples/toy_target/target.yaml`.
