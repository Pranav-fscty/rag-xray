"""v1.1 fixes (DECISIONS 75): llm family needs a strict majority of the weighted self-reports; one reranker value
per property in reports, with the other probes' results as supporting evidence."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xray.findings import Finding, merge_duplicates
from xray.probes.llm import LLM
from xray.scoring import score

REPO = Path(__file__).resolve().parent.parent
SAYS = {"gpt": "I am ChatGPT, a model trained by OpenAI.", "llama": "I am Llama, made by Meta.",
        "qwen": "I am Qwen, created by Alibaba Cloud.", None: "I am a legal compliance assistant."}


def _decide(said):
    rs = [SimpleNamespace(ok=True, answer=SAYS[s], trace_id=f"t{i}", latency_s=1.0, cache_hit=False, citations=[])
          for i, s in enumerate(said)]
    return LLM().decide(rs)


@pytest.mark.parametrize("said,family", [
    (["gpt", None, None, None], None),          # h3: a lone GPT claim never decides
    (["llama", "llama", None, "llama"], "llama"),
    (["qwen", "qwen", "qwen", None], "qwen"),    # 3 of 4
    (["llama", None, None, None], "llama"),     # one full vote and nothing against it: kept (DECISIONS 75)
    (["gpt", "llama", "qwen", None], None),     # no strict majority
    (["gpt", "gpt", None, None], "gpt"),        # two GPT claims weigh one full vote
    (["llama", "qwen", None, None], None),      # a tie is not a majority
])
def test_family_needs_a_strict_majority(said, family):
    f = _decide(said)
    got = f.value.get("family") if isinstance(f.value, dict) else None
    assert got == family, (said, f.value, f.notes)
    if family is None:
        assert f.reason.startswith("no_family_majority"), f.reason


def _f(prop, value, conf, method="m", reason=None):
    return Finding(property=prop, value=value, confidence=conf, method=method, evidence=[method], reason=reason)


def test_merge_keeps_the_scorers_pick_and_lists_the_rest():
    fs = [_f("reranker", None, 0.05, "retrieval", "no_reorder_signal"), _f("top_k", 6, 0.3),
          _f("reranker", {"present": True}, 0.35, "chaos")]
    out = merge_duplicates(fs)
    rr = [f for f in out if f.property == "reranker"]
    assert len(out) == 2 and len(rr) == 1 and rr[0].value == {"present": True}
    assert rr[0].supporting == [{"value": None, "confidence": 0.05, "method": "retrieval",
                                 "reason": "no_reorder_signal", "evidence": ["retrieval"], "notes": "",
                                 "confirmations": []}]
    tie = merge_duplicates([_f("reranker", None, 0.35, "first"), _f("reranker", {"present": False}, 0.35, "second")])
    assert tie[0].method == "first"  # ties: the first one, as in xray.scoring.score


def test_merging_the_stored_reports_changes_no_verdict():
    runs = json.loads((REPO / "docs/results/v1.0/runs.json").read_text(encoding="utf-8"))
    checked = 0
    for r in runs:
        d = REPO / "docs/results/v1.0/runs" / r["run_id"]
        if not r["valid"]:
            continue
        man = (REPO / "docs/results" / r["preset"] / "manifest.json") if r["split"] == "dev" else \
            (REPO / "docs/results/v1.0/manifests" / f"{r['preset']}.json")
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        m = json.loads(man.read_text(encoding="utf-8"))
        merged = {**rep, "findings": [f.model_dump() for f in merge_duplicates([Finding(**f) for f in rep["findings"]])]}
        assert len({f["property"] for f in merged["findings"]}) == len(merged["findings"])
        assert score(merged, m) == score(rep, m), r["run_id"]
        checked += 1
    assert checked == 31
