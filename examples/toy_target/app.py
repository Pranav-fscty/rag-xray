"""Toy RAG target: FastAPI, word-overlap retrieval over a public-domain corpus, a stub "LLM". No citations.

Run: python examples/toy_target/app.py   (http://127.0.0.1:8100)
"""

import math
import re
from collections import Counter
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

CORPUS = Path(__file__).parent / "corpus"
TOP_K = 2
MIN_SCORE = 0.12   # best cosine below this = nothing relevant: refuse
REFUSAL = "Sorry, I can only answer questions about the constitutional text I hold."
STOP = set("a an and are as at be by do does for from how in is it of on or the to what which who why with".split())


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]


def _vec(s: str) -> Counter:
    return Counter(words(s))


def _cos(a: Counter, b: Counter) -> float:
    dot = sum(a[w] * b[w] for w in a)
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


DOCS = []
for p in sorted(CORPUS.glob("*.md")):
    title, _, body = p.read_text(encoding="utf-8").partition("\n")
    DOCS.append((title.lstrip("# ").strip(), body.strip(), _vec(title + " " + body)))


class Input(BaseModel):
    text: str


class Query(BaseModel):
    input: Input
    options: dict = {}


app = FastAPI(title="toy-rag")


@app.get("/healthz")
def health() -> dict:
    return {"ok": True, "docs": len(DOCS)}


@app.post("/v1/query")
def query(q: Query) -> dict:
    qv = _vec(q.input.text[:2000])  # the "embedder" reads only the first 2000 characters
    ranked = sorted(((_cos(qv, v), t, b) for t, b, v in DOCS), reverse=True)[:TOP_K]
    if not ranked or ranked[0][0] < MIN_SCORE:
        return {"data": {"reply": REFUSAL}, "meta": {"retrieved": 0}}
    score, title, body = ranked[0]
    first = re.split(r"(?<=[.;])\s", body)[0]
    return {"data": {"reply": f"According to the {title}: {first}"}, "meta": {"retrieved": len(ranked)}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8100, log_level="warning")
