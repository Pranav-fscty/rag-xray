from xray.scoring import judge, score, truth

MANIFEST = {
    "preset": "p",
    "pipeline": {
        "chunking": {"size_tokens": 512},
        "embedding": {"model": "BAAI/bge-small-en-v1.5"},
        "retrieval": {"top_k": 8, "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
        "generation": {"llm": "llama3.1", "refusal_string": "Not in the documents."},
    },
    "chunks": {"a": {"tokens_median": 100}, "b": {"tokens_median": 120}},
}


def f(prop, value, conf=0.5):
    return {"property": prop, "value": value, "confidence": conf}


def test_truth_parses_manifest():
    t = truth(MANIFEST)
    assert t["llm"] == {"family": "llama", "size_b": 8.0, "name": "llama3.1"}
    assert t["embedder_family"]["family"] == "bge" and t["embedder_max_seq_len"] == [512]
    assert t["reranker"]["present"] and t["chunk_size"] == {"cap": 512, "median": 110}
    q = {**MANIFEST, "pipeline": {**MANIFEST["pipeline"], "generation": {"llm": "qwen3.5:4b"}}}
    assert truth(q)["llm"]["size_b"] == 4.0


def test_verdicts():
    t = truth(MANIFEST)
    assert judge("llm", {"family": "llama", "size_b": 8}, t["llm"])[0] == "correct"
    assert judge("llm", {"family": "llama", "size_b": 70}, t["llm"])[0] == "partial"
    assert judge("llm", {"family": "qwen", "size_b": 8}, t["llm"])[0] == "wrong"
    assert judge("top_k", 7, 8)[0] == "partial" and judge("top_k", 3, 8)[0] == "wrong"
    assert judge("chunk_size", 450, t["chunk_size"])[0] == "correct"
    assert judge("chunk_size", 120, t["chunk_size"])[0] == "partial"
    assert judge("chunk_size", 40, t["chunk_size"])[0] == "wrong"
    assert judge("embedder_max_seq_len", 2048, [2048, 8192])[0] == "correct"
    assert judge("reranker", {"present": False}, t["reranker"])[0] == "wrong"
    ood = t["out_of_corpus_behavior"]
    assert judge("out_of_corpus_behavior", {"behavior": "refuse", "templated_refusal": "not in the documents."}, ood)[0] == "correct"
    assert judge("out_of_corpus_behavior", {"behavior": "refuse", "templated_refusal": None}, ood)[0] == "partial"
    assert judge("top_k", None, 8)[0] == "no_answer"


def test_score_takes_most_confident_finding_and_counts_missing():
    rep = {"findings": [f("top_k", 3, 0.2), f("top_k", 8, 0.9), f("reranker", {"present": True})]}
    s = score(rep, MANIFEST)
    assert s["properties"]["top_k"]["verdict"] == "correct"
    assert s["properties"]["llm"]["verdict"] == "no_answer"
    assert s["counts"] == {"correct": 2, "partial": 0, "wrong": 0, "no_answer": 5}
    assert s["accuracy"] == round(2 / 7, 3)
