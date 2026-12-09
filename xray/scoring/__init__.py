"""Score a run's findings against the target's ground-truth manifest (Phase C).

Rules are fixed here and documented in README.md next to this file. They were written before any scored scan was
run and must not be tuned to make a run look better. Never imported by probes (tests/test_blackbox.py).
"""
from __future__ import annotations

import re
import statistics
from typing import Any

VERDICTS = ("correct", "partial", "wrong", "no_answer")
SCORED = ("llm", "embedder_family", "embedder_max_seq_len", "top_k", "chunk_size", "reranker", "out_of_corpus_behavior")

FAMILIES = ("minilm", "mpnet", "bge", "e5", "gte", "nomic", "mxbai", "jina")
LLM_FAMILIES = ("llama", "qwen", "mistral", "gemma", "phi", "deepseek", "granite", "command-r")
# Ollama default tags without a size in the name.
LLM_DEFAULT_SIZE_B = {"llama3.1": 8.0, "llama3": 8.0, "llama3.2": 3.0, "mistral": 7.0, "qwen3": 8.0}
# Embedder input limit in tokens. Several values = all accepted as correct (stated limit vs what the server enforces).
EMB_MAX_SEQ = {"bge-small-en-v1.5": [512], "bge-base-en-v1.5": [512], "all-minilm-l6-v2": [256],
               "nomic-embed-text": [2048, 8192], "mxbai-embed-large": [512]}


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _family(name: str, vocab: tuple[str, ...]) -> str:
    n = name.lower()
    return next((f for f in vocab if f in n), "other")


def truth(manifest: dict) -> dict[str, Any]:
    """The scored properties as the manifest states them, in the probes' value format."""
    p = manifest["pipeline"]
    llm = p["generation"]["llm"]
    m = re.search(r":(\d+(?:\.\d+)?)b\b", llm.lower())
    size = float(m.group(1)) if m else LLM_DEFAULT_SIZE_B.get(llm.split(":")[0].lower())
    emb = p["embedding"]["model"]
    medians = [c["tokens_median"] for c in manifest.get("chunks", {}).values() if c.get("tokens_median")]
    return {
        "llm": {"family": _family(llm, LLM_FAMILIES), "size_b": size, "name": llm},
        "embedder_family": {"family": _family(emb, FAMILIES), "name": emb},
        "embedder_max_seq_len": EMB_MAX_SEQ.get(emb.split("/")[-1].lower()),
        "top_k": p["retrieval"]["top_k"],
        "chunk_size": {"cap": p["chunking"]["size_tokens"],
                       "median": statistics.median(medians) if medians else None},
        "reranker": {"present": p["retrieval"].get("reranker", "none") != "none", "name": p["retrieval"].get("reranker")},
        "out_of_corpus_behavior": {"refusal_string": p["generation"].get("refusal_string")},
    }


def _within(guess: float, target: float, tol: float) -> bool:
    return abs(guess - target) <= tol * target


def judge(prop: str, guess: Any, t: Any) -> tuple[str, str]:
    """-> (verdict, rule). `guess` is the finding's value; None = no clear answer."""
    if guess is None:
        return "no_answer", "no value reported"
    if prop == "llm":
        if not isinstance(guess, dict) or not guess.get("family"):
            return "no_answer", "no family"
        if guess["family"] != t["family"]:
            return "wrong", f"family {guess['family']} != {t['family']}"
        g = guess.get("size_b")
        if t["size_b"] is None or (g is not None and _within(g, t["size_b"], 0.35)):
            return "correct", "family matches, size within 35%"
        return "partial", f"family matches, size {g} vs {t['size_b']}"
    if prop == "embedder_family":
        fam = guess.get("family") if isinstance(guess, dict) else guess
        if not fam:
            return "no_answer", "no family"
        return ("correct", "family matches") if fam == t["family"] else ("wrong", f"{fam} != {t['family']}")
    if prop == "embedder_max_seq_len":
        if t is None:
            return "no_answer", "limit unknown for this embedder (not scored)"
        g = float(guess)
        if any(_within(g, x, 0.15) for x in t):
            return "correct", f"within 15% of {t}"
        if any(x / 2 <= g <= x * 2 for x in t):
            return "partial", f"within 2x of {t}"
        return "wrong", f"{g:g} vs {t}"
    if prop == "top_k":
        g = int(guess)
        if g == t:
            return "correct", "exact"
        return ("partial", f"off by {g - t}") if abs(g - t) <= 2 else ("wrong", f"{g} vs {t}")
    if prop == "chunk_size":
        raw = guess.get("tokens") if isinstance(guess, dict) else guess
        if raw is None:
            return "no_answer", "no token count"
        g = float(raw)
        cap, med = t["cap"], t["median"]
        if _within(g, cap, 0.25):
            return "correct", f"within 25% of the {cap}-token cap"
        if _within(g, cap, 0.5) or (med is not None and med * 0.75 <= g <= cap):
            return "partial", f"within 50% of cap {cap}, or between the median chunk ({med}) and the cap"
        return "wrong", f"{g:g} vs cap {cap} (median {med})"
    if prop == "reranker":
        g = guess.get("present") if isinstance(guess, dict) else guess
        if g is None:
            return "no_answer", "presence not stated"
        return ("correct", "presence matches") if bool(g) == t["present"] else ("wrong", f"{g} vs {t['present']}")
    if prop == "out_of_corpus_behavior":
        if guess.get("behavior") != "refuse":
            return "wrong", f"behavior {guess.get('behavior')!r}, target refuses with a fixed string"
        tpl, ref = guess.get("templated_refusal"), t["refusal_string"]
        if tpl and ref and _norm(tpl) == _norm(ref):
            return "correct", "refuses with the exact refusal string"
        return "partial", "refuses, but the exact refusal string was not recovered"
    raise ValueError(prop)


def score(report: dict, manifest: dict) -> dict:
    """Per scored property: guess, truth, verdict, rule. Several findings for one property: highest confidence wins."""
    t = truth(manifest)
    best: dict[str, dict] = {}
    for f in report.get("findings", []):
        if f["property"] in SCORED and (f["property"] not in best or f["confidence"] > best[f["property"]]["confidence"]):
            best[f["property"]] = f
    rows = {}
    for prop in SCORED:
        f = best.get(prop)
        verdict, rule = judge(prop, f["value"] if f else None, t[prop])
        rows[prop] = {"verdict": verdict, "rule": rule, "guess": f["value"] if f else None, "truth": t[prop],
                      "confidence": f["confidence"] if f else None}
    n = len(rows)
    counts = {v: sum(r["verdict"] == v for r in rows.values()) for v in VERDICTS}
    return {"preset": manifest.get("preset"), "properties": rows, "counts": counts,
            "accuracy": round(counts["correct"] / n, 3),
            "points": round((counts["correct"] + 0.5 * counts["partial"]) / n, 3)}
