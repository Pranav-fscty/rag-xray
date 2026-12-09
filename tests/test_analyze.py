"""scripts/analyze.py on recorded dev scans: tables add up, and held-out score files carry no ground truth."""
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import analyze  # noqa: E402

DEV = {"20261129-035946-072306": "default", "20261129-043755-b0f1c5": "no_reranker", "20261129-051453-a7e864": "minilm",
       "20261129-052910-662819": "nomic", "20261129-054838-960e9c": "small_llm"}


def test_analyze_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "OUT", tmp_path)
    monkeypatch.setattr(analyze, "RUNS_OUT", tmp_path / "runs")
    held = tmp_path / "heldout"
    held.mkdir()
    runs = []
    for rid, preset in DEV.items():
        runs.append({"run_id": rid, "preset": preset, "split": "dev", "code": "v1.0", "rep": 1, "valid": True, "note": ""})
    # pretend copies of three recorded scans are a held-out preset "hA" (two v1.0 reps + one pre-v1.0 scan)
    shutil.copyfile(REPO / "docs/results/default/manifest.json", held / "hA.json")
    src = tmp_path / "src_runs"
    shutil.copytree(REPO / "tests" / "fixtures" / "dev_runs", src)
    for new, old, code, rep in (("hA-1", "20261129-035946-072306", "v1.0", 1), ("hA-2", "20261129-043755-b0f1c5", "v1.0", 2),
                                ("hA-pre", "20261129-051453-a7e864", "pre-v1.0", 1)):
        shutil.copytree(src / old, src / new)
        runs.append({"run_id": new, "preset": "hA", "split": "heldout", "code": code, "rep": rep, "valid": True, "note": ""})
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    analyze.collect(src)
    analyze.do_score(held)
    analyze.write_summary()
    s = json.loads((tmp_path / "summary.json").read_text())
    dev = s["dev"]["overall"]
    assert dev["cells"] == 35 and dev["correct"] + dev["partial"] + dev["wrong"] + dev["no_answer"] == 35
    stored = [json.loads((REPO / "docs/results" / p / "score.json").read_text()) for p in DEV.values()]
    assert dev["correct"] == sum(x["counts"]["correct"] for x in stored)  # same rules, same reports -> same verdicts
    assert set(s["heldout"]["flips"]) and s["pre_vs_v1_heldout"]["cells"][0]["v1_0"]
    assert s["dev"]["cache_hits_total"] == 0 and s["dev"]["requests_per_scan"]["min"] > 50
    assert (tmp_path / "summary.md").read_text().startswith("# v1.0 evaluation summary")
    for rid in ("hA-1", "hA-2", "hA-pre"):  # held-out score files: no truth, no quoted truth
        txt = (tmp_path / "runs" / rid / "score.json").read_text()
        assert '"truth"' not in txt and "llama3.1" not in txt and "bge-small" not in txt and "[512]" not in txt, txt[:500]
