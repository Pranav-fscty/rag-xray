"""Probe v4 offline check (DECISIONS 55): run the repeated-section chunk size rule (C) on
the committed dev-preset traces (tests/fixtures/dev_runs/, the probe-v2 scans in docs/results/), without sending any
request, and judge them with the fixed scoring rules against each preset's manifest (evaluation only; probes never
see manifests). The context probe's per-topic questions are the same in v2 and v4, so their recorded replies are
exactly what v4 would read. Needs the target file's corpus_dir.

Usage: python scripts/probe_v4_offline.py [--out docs/results/probe_v4/offline.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xray.client import XrayClient  # noqa: E402
from xray.config import load_profile  # noqa: E402
from xray.probes.common import ONE_SENTENCE  # noqa: E402
from xray.probes.context import chunk_from_repeats  # noqa: E402
from xray.scoring import judge, truth  # noqa: E402
from xray.target import load_target  # noqa: E402
from xray.trace import TraceStore  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "dev_runs"
RUNS = {"default": "20261129-035946-072306", "no_reranker": "20261129-043755-b0f1c5", "minilm": "20261129-051453-a7e864",
        "nomic": "20261129-052910-662819", "small_llm": "20261129-054838-960e9c"}
# older full dev scans (probe v1, 2026-11-21 and 2026-11-24; same per-topic context questions), kept only in the
# gitignored runs/ directory: used if present, marked "runs/" in the output. A run whose per-topic replies were read
# from X-Ray's response cache is excluded: on 2026-11-21 those were the first default scan's replies (DECISIONS 33)
OLDER = {"default": ["20261121-075121-7dc0f6", "20261121-120304-b16de7", "20261124-025419-83e949"],
         "no_reranker": ["20261121-122623-5eb6b0", "20261124-033903-54154e"],
         "minilm": ["20261121-124408-b873ad", "20261124-040311-69a02b"],
         "nomic": ["20261121-125502-537822", "20261124-041737-519e0a"],
         "small_llm": ["20261121-130848-81899c", "20261124-043519-1c500c"]}


async def base_replies(s, run: Path, questions: list[str]):
    async with XrayClient(s, replay=TraceStore.load(run)) as c:
        return [await c.ask(q, probe="context") for q in questions]


def main(out: Path) -> dict:
    _, s = load_target(ROOT / "targets" / "compliance-copilot.yaml")
    topics = load_profile(s.question_profile)["topics"]
    qs = [ONE_SENTENCE.format(t) for t in topics]
    rows, excluded = [], []
    todo = [(p, FIXTURES / r) for p, r in RUNS.items()]
    todo += [(p, ROOT / "runs" / r) for p, rs in OLDER.items() for r in rs if (ROOT / "runs" / r / "traces.jsonl").exists()]
    for preset, run in todo:
        run_id = run.name if run.parent == FIXTURES else f"runs/{run.name}"
        stored = json.loads((ROOT / "docs" / "results" / preset / "score.json").read_text(encoding="utf-8"))["properties"]
        t = truth(json.loads((ROOT / "docs" / "results" / preset / "manifest.json").read_text(encoding="utf-8")))
        base = asyncio.run(base_replies(s, run, qs))
        if any(r.cache_hit for r in base):
            excluded.append({"preset": preset, "run_id": run_id, "why": "per-topic replies read from the response cache"})
            continue
        est, why, notes = chunk_from_repeats(base, s.corpus_dir)
        cs = est["value"] if est else None
        for prop, guess, conf, reason, note in (("chunk_size", cs, est["confidence"] if est else 0, why or None, notes),):
            verdict = judge(prop, guess, t[prop])[0] if guess is not None else "no_answer"
            rows.append({"preset": preset, "run_id": run_id, "property": prop, "guess": guess, "confidence": conf,
                         "reason": reason, "verdict_v4": verdict, "verdict_stored": stored[prop]["verdict"],
                         "notes": note})
    res = {"excluded": excluded, "rows": rows, "wrong_added": [r for r in rows if r["verdict_v4"] == "wrong" and r["verdict_stored"] != "wrong"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "probe_v4" / "offline.json")
    res = main(ap.parse_args().out)
    for r in res["rows"]:
        print(f"{r['preset']:12} {r['run_id'][-6:]} {r['property']:11} {str(r['guess']):18} {str(r['reason']):28} "
              f"stored {r['verdict_stored']:9} -> v4 {r['verdict_v4']}")
    print("excluded:", [(x["preset"], x["run_id"]) for x in res["excluded"]])
    print("wrong verdicts added:", len(res["wrong_added"]))
