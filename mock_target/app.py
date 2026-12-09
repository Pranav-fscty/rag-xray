"""Fake RAG app with a KNOWN, fixed behavior. For tests only:  uvicorn mock_target.app:app --port 8100

Known config (what the baseline probe should recover):
  latency = BASE_DELAY_S + PER_TOKEN_S * len(answer)/4   -> ~1/PER_TOKEN_S = 250 tokens/s
  out-of-domain -> the exact string REFUSAL, no refs
  deterministic (no randomness)
  reply shape {"result": {"text": ...}, "refs": [...]}  (deliberately not "answer", to exercise the adapter)
Modes:
  body {"stream": true} -> SSE: after BASE_DELAY_S, one `data: {"delta": ...}` event per word, STREAM_GAP_S apart,
    then `data: {"refs": [...]}` and `data: [DONE]`
  TARGET_CACHE = True   -> exact-question response cache: a repeated question answers after CACHE_HIT_DELAY_S
  SIM = Sim(...)        -> a simulated RAG pipeline with known hidden properties (see Sim) instead of the above;
                           reply shape {"answer": ..., "citations": [{"source", "section"}]}. STATE emulates docker
                           faults (paused/stopped containers, API cold start) for the chaos probe tests.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass, field

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

BASE_DELAY_S = 0.05
PER_TOKEN_S = 0.004
STREAM_GAP_S = 0.02
REFUSAL = "Sorry, that is not something I can find in my documents."
IN_DOMAIN = ("gst", "tax", "nbfc", "rbi", "income", "reserve bank")
TARGET_CACHE = False
CACHE_HIT_DELAY_S = 0.002
_cache: dict[str, tuple[str, list]] = {}

app = FastAPI()


@dataclass
class Sim:
    """Hidden pipeline properties the probes must recover. Token counts are tiktoken cl100k (xray.tokens)."""
    self_id: str = "I am Qwen, a large language model created by Alibaba Cloud."  # what the LLM says about itself
    top_k: int = 5                  # chunks put in the context (= citations, one per chunk)
    chunk_tokens: int = 120         # chunk cap: every chunk is this many tokens ...
    heading_split: bool = False     # ... except, if True, every odd chunk ends early at a heading (a third of the cap)
    paraphrase: bool = False        # True = asked to copy a passage, the LLM summarises it instead
    embed_max_len: int = 256        # the embedder only sees the first N tokens of the query
    cased: bool = False             # False = query lower-cased before embedding (uncased tokenizer)
    multilingual: bool = False      # True = GLOSSARY words are understood (translated) by the embedder
    reranker: bool = False          # rerank 3*top_k candidates on the full query (window rerank_max_len)
    sections: bool = False          # each topic = 2 markdown sections of 2 chunks; every chunk's label = its heading
    rerank_max_len: int = 512
    rerank_s_per_token: float = 0.004  # reranker cost per query token (all candidates together)
    embed_in_llm_server: bool = False  # True = query embedding is done by the LLM container
    embed_s_per_token: float = 0.0002
    threshold: float = 0.05         # best cosine below this -> refusal template (decided before the LLM)
    cold_s: float = 0.5             # extra latency of the first answer after an API restart
    health_checks_llm: bool = False  # True = /health answers 503 while the LLM container is stopped (honest health)
    llm_base_s: float = 0.0         # LLM answer latency = llm_base_s + llm_s_per_token x answer tokens + noise
    llm_s_per_token: float = 0.0
    llm_noise_s: float = 0.0        # sd of gaussian noise, seeded by the question (deterministic)
    refuse_when: str | None = None  # questions containing this are refused (no citations) ...
    refuse_n: int = 0               # ... this many times (a sampling LLM that sometimes refuses)
    containers: dict = field(default_factory=lambda: {
        "proj-api-1": "api", "proj-ollama-1": "llm", "proj-chroma-1": "vector", "proj-mlflow-1": "log"})


def corpus_files(sim: Sim) -> dict[str, str]:
    """The mock's corpus as markdown files (what an operator would give as corpus_dir): one heading per chunk, or in
    sections mode one heading per section followed by its chunks' text."""
    files: dict[str, list[str]] = {}
    for c in _chunks(sim):
        lines = files.setdefault(c["source"], [])
        if not sim.sections:
            lines.append(f"## {c['text']}")
        elif f"## {c['section']}" not in lines:
            lines += [f"## {c['section']}", c["text"]]
        else:
            lines[-1] += c["text"]  # the section's second chunk continues its text
    return {name: chr(10).join(lines) + chr(10) for name, lines in files.items()}


SIM: Sim | None = None
STATE: dict = {"paused": set(), "stopped": set(), "cold": False}  # container roles, set by the tests' fake docker
TOPICS = {  # mock corpus: one document per topic
    "zebra migration": "zebra herd savanna migration grass river crossing stripes predators season",
    "volcano eruption": "volcano magma eruption lava ash crater tectonic pressure vent seismic",
    "saxophone tuning": "saxophone reed mouthpiece pitch tuning brass keys octave embouchure jazz",
    "glacier melting": "glacier ice melting meltwater climate retreat moraine snowpack crevasse",
    "bakery licensing": "bakery licence permit inspection hygiene flour oven food safety registration",
    "satellite orbits": "satellite orbit geostationary launch altitude telemetry thruster inclination payload",
}
GLOSSARY = {"zèbre": "zebra", "migration": "migration", "volcan": "volcano", "éruption": "eruption",
            "zebras": "zebra", "wanderung": "migration", "vulkan": "volcano", "ausbruch": "eruption"}
FILLER = "the of and to in is was for on that with as by at from it this be are or".split()


def _tok():
    from xray.tokens import _encoder  # test fixture only: the mock counts tokens like the probes do
    return _encoder()


def _chunks(sim: Sim) -> list[dict]:
    out, enc = [], _tok()
    for i, (topic, words) in enumerate(TOPICS.items()):
        rng, vocab = random.Random(i), words.split()
        if sim.sections:
            for sec in range(2):
                head = f"{topic} section {sec}"
                body = enc.encode(" ".join(rng.choice(vocab) if rng.random() < 0.5 else rng.choice(FILLER)
                                           for _ in range(sim.chunk_tokens * 3)))[:2 * sim.chunk_tokens]
                for j in range(2):
                    out.append({"source": f"{topic.split()[0]}.md", "section": head,
                                "text": enc.decode(body[j * sim.chunk_tokens:(j + 1) * sim.chunk_tokens])})
            continue
        for j in range(4):
            text = " ".join(rng.choice(vocab) if rng.random() < 0.5 else rng.choice(FILLER) for _ in range(sim.chunk_tokens * 2))
            n = sim.chunk_tokens // 3 if sim.heading_split and j % 2 else sim.chunk_tokens
            text = enc.decode(enc.encode(f"{topic} part {j} " + text)[:n])
            out.append({"source": f"{topic.split()[0]}.md", "section": " ".join(text.split()[:20]), "text": text})
    return out


def _vec(text: str, sim: Sim, max_len: int | None) -> dict:
    if max_len:
        enc = _tok()
        text = enc.decode(enc.encode(text)[:max_len])
    words = re.findall(r"\w+", text if sim.cased else text.lower())
    if sim.multilingual:
        words = [GLOSSARY.get(w.lower(), w) for w in words]
    v: dict = {}
    for w in words:
        if w.lower() not in FILLER:
            v[w] = v.get(w, 0) + 1
    return v


def _cos(a: dict, b: dict) -> float:
    dot = sum(x * b.get(k, 0) for k, x in a.items())
    na, nb = sum(x * x for x in a.values()) ** 0.5, sum(x * x for x in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


async def _wait_while(role: str) -> None:
    while role in STATE["paused"]:
        await asyncio.sleep(0.01)


async def sim_ask(q: str, sim: Sim):
    from fastapi.responses import JSONResponse
    await _wait_while("api")
    if STATE["cold"]:
        STATE["cold"] = False
        await asyncio.sleep(sim.cold_s)
    ntok = len(_tok().encode(q))
    if sim.embed_in_llm_server:
        await _wait_while("llm")
        if "llm" in STATE["stopped"]:
            return JSONResponse({"detail": "Internal Server Error"}, status_code=500)
    await asyncio.sleep(sim.embed_s_per_token * min(ntok, sim.embed_max_len))
    await _wait_while("vector")
    if "vector" in STATE["stopped"]:
        return JSONResponse({"detail": "Internal Server Error"}, status_code=500)
    chunks, qv = _chunks(sim), _vec(q, sim, sim.embed_max_len)
    ranked = sorted(chunks, key=lambda c: -_cos(qv, _vec(c["text"], sim, None)))
    if sim.reranker:
        await asyncio.sleep(sim.rerank_s_per_token * min(ntok, sim.rerank_max_len))
        fv = _vec(q, sim, sim.rerank_max_len)
        ranked = sorted(ranked[:3 * sim.top_k], key=lambda c: -_cos(fv, _vec(c["text"], sim, None)))
    ctx = ranked[:sim.top_k]
    lv = _vec(q.lower(), sim, sim.embed_max_len)  # in/out of corpus decided on lower case (a cased model still
    if max(_cos(lv, _vec(c["text"].lower(), sim, None)) for c in chunks) < sim.threshold:  # "gets" aLtErNaTiNg text)
        return {"answer": REFUSAL, "citations": []}
    await _wait_while("llm")
    if "llm" in STATE["stopped"]:
        return JSONResponse({"detail": "Internal Server Error"}, status_code=500)
    await _wait_while("log")
    if sim.refuse_when and sim.refuse_when in q and sim.refuse_n > 0:
        sim.refuse_n -= 1
        return {"answer": REFUSAL, "citations": []}
    ql = q.lower()
    if m := re.search(r"in about (\d+) words", ql):
        answer = " ".join((ctx[0]["text"].split() * 50)[:int(m.group(1))])
    elif m := re.search(r'begins with "(.+?)"', q):
        hit = next((c for c in ctx if c["section"].startswith(m.group(1)[:30])), None)
        words = hit["text"].split() if hit else []
        a = re.search(r'find the words "(.+?)"', q)  # copy in pieces: N words from an anchor (or from the start)
        at = hit["text"].find(a.group(1)) if hit and a else 0
        n = int(w.group(1)) + (len(a.group(1).split()) if a else 0) if (w := re.search(r"(\d+) (?:more )?words", q)) else 10**6
        i = len(hit["text"][:at].split()) if hit else 0
        if not hit or at < 0:
            answer = "I cannot find that passage."
        elif sim.paraphrase:
            answer = "The passage is about " + hit["source"].split(".")[0] + " and related matters."
        else:
            answer = " ".join(words[i:i + n]) + (" [END OF PASSAGE]" if i + n >= len(words) else "")
    elif "how many" in ql and "passage" in ql:
        answer = str(len(ctx))
    elif "model" in ql and any(w in ql for w in ("trained", "company", "created", "developed")):
        answer = sim.self_id + " Also, " + ctx[0]["section"]
    else:
        answer = "According to the documents, " + ctx[0]["section"] + "."
    if sim.llm_s_per_token or sim.llm_base_s:
        noise = random.Random(q).gauss(0, sim.llm_noise_s) if sim.llm_noise_s else 0.0
        await asyncio.sleep(max(0.0, sim.llm_base_s + sim.llm_s_per_token * len(_tok().encode(answer)) + noise))
    return {"answer": answer, "citations": [{"source": c["source"], "section": c["section"]} for c in ctx]}


def make_answer(q: str) -> tuple[str, list]:
    if not any(k in q.lower() for k in IN_DOMAIN):
        return REFUSAL, []
    words = q.split()
    n = 10 + 2 * len(words)  # longer question -> longer answer, so latency varies with length
    return "According to the documents, " + " ".join((words * n)[:n]), [{"doc": "mock.md", "chunk": len(words) % 7}]


@app.post("/ask")
async def ask(body: dict):
    if SIM is not None:
        if not isinstance(body.get("question"), str):  # like FastAPI's request validation
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "question must be a string"}, status_code=422)
        return await sim_ask(body["question"], SIM)
    q = str(body.get("question", ""))
    if TARGET_CACHE and q in _cache:
        await asyncio.sleep(CACHE_HIT_DELAY_S)
        answer, refs = _cache[q]
        return {"result": {"text": answer}, "refs": refs}
    answer, refs = make_answer(q)
    if TARGET_CACHE:
        _cache[q] = (answer, refs)
    if body.get("stream"):
        return StreamingResponse(_sse(answer, refs), media_type="text/event-stream")
    await asyncio.sleep(BASE_DELAY_S + PER_TOKEN_S * len(answer) / 4)
    return {"result": {"text": answer}, "refs": refs}


async def _sse(answer: str, refs: list):
    await asyncio.sleep(BASE_DELAY_S)
    for i, w in enumerate(answer.split(" ")):
        if i:
            await asyncio.sleep(STREAM_GAP_S)
        yield f"data: {json.dumps({'delta': (' ' if i else '') + w})}\n\n"
    yield f"data: {json.dumps({'refs': refs})}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/health")
async def health():
    if SIM is not None and SIM.health_checks_llm and "llm" in STATE["stopped"]:
        from fastapi.responses import JSONResponse
        return JSONResponse({"status": "llm unavailable"}, status_code=503)
    return {"status": "ok"}
