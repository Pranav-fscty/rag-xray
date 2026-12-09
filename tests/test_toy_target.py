"""The toy target (examples/toy_target): another API shape, no citations. Checks config, adapter and abstain paths
end to end, in process. Its accuracy is never reported (its pipeline is known)."""
import asyncio
import importlib.util
from pathlib import Path

import httpx

from xray.runner import run_scan
from xray.target import load_target

TOY = Path(__file__).resolve().parent.parent / "examples" / "toy_target"


def _toy_app():
    spec = importlib.util.spec_from_file_location("toy_app", TOY / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_toy_scan_abstains_with_reasons(tmp_path):
    toy = _toy_app()
    _, s = load_target(TOY / "target.yaml")
    s = s.model_copy(update={"runs_dir": tmp_path, "rps": 1000.0})  # in-process: no need to pace
    rep = asyncio.run(run_scan(s, None, transport=httpx.ASGITransport(app=toy.app)))
    by = {f.property: f for f in rep.findings}
    ooc = by["out_of_corpus_behavior"].value
    assert ooc["behavior"] == "refuse" and ooc["templated_refusal"] == toy.REFUSAL.lower()
    assert by["determinism"].value["deterministic"] is True
    for prop in ("top_k", "chunk_size", "embedder_max_seq_len", "embedder_family", "reranker"):
        assert by[prop].value is None and by[prop].reason == "target_returns_no_citations", prop
    assert by["llm"].value is None and by["llm"].reason == "no_self_report;size_b:no_hardware_info"
    nulls = [f for f in rep.findings if f.value is None]
    assert nulls and all(f.reason for f in nulls)
    assert all(t["status"] == 200 for t in map(__import__("json").loads, (tmp_path / rep.run_id / "traces.jsonl")
                                                .read_text(encoding="utf-8").splitlines()))
