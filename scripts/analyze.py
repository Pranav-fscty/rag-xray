"""Phase 4 analysis: score the v1.0 evaluation scans and write docs/results/v1.0/{summary.json, summary.md, *.svg}.

Input: docs/results/v1.0/runs.json, written by the evaluator:
  [{"run_id": "...", "preset": "default" | "h1" ..., "split": "dev" | "heldout", "code": "v1.0" | "pre-v1.0",
    "rep": 1, "valid": true, "note": ""}, ...]

Stages (all idempotent):
  collect  copy each run's report.json + meta.json (+ faults.jsonl) from runs/<id>/ into docs/results/v1.0/runs/<id>/
           and write trace_stats.json there (requests, attempts, cache hits, wall time) from traces.jsonl
  score    score every run against its preset's manifest with the unchanged rules (xray.scoring); dev manifests come
           from docs/results/<preset>/manifest.json, held-out ones from --heldout-dir. For held-out runs the truth
           values are stripped before writing score.json, so nothing from the held-out manifests lands in the repo.
  summary  build summary.json, summary.md and the SVG figures from the committed files only

Usage: python scripts/analyze.py [collect] [score --heldout-dir DIR] [summary]   (no stage = collect score summary)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xray.scoring import SCORED, VERDICTS, score  # noqa: E402

OUT = ROOT / "docs" / "results" / "v1.0"
RUNS_OUT = OUT / "runs"
BINS = [(0.0, 0.3), (0.3, 0.6), (0.6, 1.01)]
SMALL_N = 10  # fewer answered cells than this in a bin: say it's too few to conclude anything


def load_runs() -> list[dict]:
    return json.loads((OUT / "runs.json").read_text(encoding="utf-8"))


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------- collect ----------------
def trace_stats(trace_file: Path) -> dict:
    recs = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    final = [r for r in recs if r.get("final", True)]
    ts = sorted(datetime.fromisoformat(r["ts"]) for r in recs if r.get("ts"))
    return {"requests": len(final), "attempts": len(recs), "cache_hits": sum(bool(r.get("cache_hit")) for r in recs),
            "failed": sum(not (200 <= (r.get("status") or 0) < 300) for r in final),
            "budget_skipped": sum(str(r.get("error") or "").startswith("budget") for r in final),
            "first_ts": ts[0].isoformat() if ts else None, "last_ts": ts[-1].isoformat() if ts else None}


def collect(runs_dir: Path) -> None:
    for r in load_runs():
        src, dst = runs_dir / r["run_id"], RUNS_OUT / r["run_id"]
        if not (src / "traces.jsonl").exists():
            print(f"collect: {r['run_id']} has no traces in {src}; skipped")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("report.json", "meta.json", "faults.jsonl", "traces.jsonl", "target.yaml"):  # traces: replayable
            if (src / f).exists():
                shutil.copyfile(src / f, dst / f)
        meta = _read(dst / "meta.json") if (dst / "meta.json").exists() else {}
        if meta.get("target_dir"):  # no absolute local paths in the repo: keep it relative to the repo root
            meta["target_dir"] = Path(os.path.relpath(meta["target_dir"], ROOT)).as_posix()
            (dst / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (dst / "trace_stats.json").write_text(json.dumps(trace_stats(src / "traces.jsonl"), indent=2) + "\n",
                                              encoding="utf-8")


# ---------------- score ----------------
def manifest_for(r: dict, heldout_dir: Path | None) -> Path:
    if r["split"] == "dev":
        return ROOT / "docs" / "results" / r["preset"] / "manifest.json"
    if heldout_dir is None:
        raise SystemExit("score: held-out runs need --heldout-dir")
    return heldout_dir / f"{r['preset']}.json"


def do_score(heldout_dir: Path | None) -> None:
    for r in load_runs():
        d = RUNS_OUT / r["run_id"]
        if not (d / "report.json").exists():
            continue
        sc = score(_read(d / "report.json"), _read(manifest_for(r, heldout_dir)))
        if r["split"] == "heldout":  # keep held-out ground truth out of the repo: verdicts and guesses only
            sc["preset"] = r["preset"]
            for row in sc["properties"].values():
                row.pop("truth", None)
                row["rule"] = _redact_rule(row["rule"])
        (d / "score.json").write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")


def _redact_rule(rule: str) -> str:
    """Scoring rules quote the truth (e.g. 'size 7 vs 4.0', 'within 15% of [512]'): keep only the rule's kind."""
    for kind in ("family matches", "exact", "presence matches", "refuses with the exact refusal string",
                 "refuses, but the exact refusal string was not recovered", "no value reported", "no family",
                 "no token count", "presence not stated", "limit unknown for this embedder (not scored)"):
        if rule.startswith(kind):
            return kind
    head = rule.split(" ")[0]
    return {"within": "within tolerance", "off": "off by <= 2", "behavior": "wrong behavior"}.get(head, "mismatch")


# ---------------- summary ----------------
def _agg(cells: list[str]) -> dict:
    c = Counter(cells)
    n, ans = len(cells), len(cells) - c["no_answer"]
    return {"cells": n, **{v: c[v] for v in VERDICTS}, "answered": ans,
            "coverage": round(ans / n, 3) if n else None,
            "accuracy": round(c["correct"] / n, 3) if n else None,
            "precision_strict": round(c["correct"] / ans, 3) if ans else None,
            "precision_half": round((c["correct"] + 0.5 * c["partial"]) / ans, 3) if ans else None}


def _spread(per_rep: dict[int, dict], key: str) -> dict:
    xs = [a[key] for a in per_rep.values() if a.get(key) is not None]
    return {"mean": round(statistics.mean(xs), 3), "min": min(xs), "max": max(xs), "n_reps": len(xs)} if xs else {}


def summary() -> dict:
    runs = [r for r in load_runs() if (RUNS_OUT / r["run_id"] / "score.json").exists()]
    for r in runs:
        r["score"] = _read(RUNS_OUT / r["run_id"] / "score.json")
        r["stats"] = _read(RUNS_OUT / r["run_id"] / "trace_stats.json")
        rep = _read(RUNS_OUT / r["run_id"] / "report.json")
        r["wall_s"] = (datetime.fromisoformat(rep["finished_at"]) - datetime.fromisoformat(rep["started_at"])).total_seconds() \
            if rep.get("finished_at") else None
    cur = [r for r in runs if r["code"] == "v1.0" and r["valid"]]
    out: dict = {"generated_by": "scripts/analyze.py", "runs": [
        {k: r[k] for k in ("run_id", "preset", "split", "code", "rep", "valid", "note")} | {"accuracy": r["score"]["accuracy"]}
        for r in runs], "invalid_runs": [r["run_id"] for r in load_runs() if not r["valid"]]}  # also unscored ones
    for split in ("heldout", "dev"):
        rs = [r for r in cur if r["split"] == split]
        if not rs:
            continue
        cells = [r["score"]["properties"][p]["verdict"] for r in rs for p in SCORED]
        per_rep = {k: _agg([r["score"]["properties"][p]["verdict"] for r in rs if r["rep"] == k for p in SCORED])
                   for k in sorted({r["rep"] for r in rs})}
        per_prop = {p: _agg([r["score"]["properties"][p]["verdict"] for r in rs]) for p in SCORED}
        per_preset = {}
        for preset in sorted({r["preset"] for r in rs}):
            prs = [r for r in rs if r["preset"] == preset]
            per_preset[preset] = {"reps": len(prs), **_agg([r["score"]["properties"][p]["verdict"] for r in prs for p in SCORED]),
                                  "accuracy_per_rep": [r["score"]["accuracy"] for r in sorted(prs, key=lambda x: x["rep"])]}
        flips = {}
        for preset in sorted({r["preset"] for r in rs}):
            prs = sorted([r for r in rs if r["preset"] == preset], key=lambda x: x["rep"])
            for p in SCORED:
                vs = [r["score"]["properties"][p]["verdict"] for r in prs]
                if len(set(vs)) > 1:
                    flips[f"{preset}/{p}"] = vs
        bins = []
        for lo, hi in BINS:
            v = [r["score"]["properties"][p]["verdict"] for r in rs for p in SCORED
                 if r["score"]["properties"][p]["verdict"] != "no_answer"
                 and lo <= (r["score"]["properties"][p]["confidence"] or 0) < hi]
            a = _agg(v)
            bins.append({"confidence": f"[{lo}, {min(hi, 1.0)}{')' if hi < 1 else ']'}", "answered": len(v),
                         "correct": a["correct"], "partial": a["partial"], "wrong": a["wrong"],
                         "precision_strict": a["precision_strict"], "too_few_to_conclude": len(v) < SMALL_N})
        cost = [{"run_id": r["run_id"], "preset": r["preset"], "rep": r["rep"], "requests": r["stats"]["requests"],
                 "attempts": r["stats"]["attempts"], "cache_hits": r["stats"]["cache_hits"],
                 "failed": r["stats"]["failed"], "wall_min": round(r["wall_s"] / 60, 1) if r["wall_s"] else None}
                for r in sorted(rs, key=lambda x: (x["preset"], x["rep"]))]
        out[split] = {"overall": _agg(cells), "per_rep": per_rep,
                      "spread": {k: _spread(per_rep, k) for k in ("accuracy", "coverage", "precision_strict", "precision_half")},
                      "per_property": per_prop, "per_preset": per_preset, "flips": flips, "confidence_bins": bins,
                      "cost": cost, "cache_hits_total": sum(c["cache_hits"] for c in cost),
                      "requests_per_scan": _stats([c["requests"] for c in cost]),
                      "wall_min_per_scan": _stats([c["wall_min"] for c in cost if c["wall_min"] is not None])}
    # pre-v1.0 vs v1.0 on held-out presets, cell by cell
    pre = {r["preset"]: r for r in runs if r["code"] == "pre-v1.0" and r["split"] == "heldout" and r["valid"]}
    cmp_rows, pre_cells = [], []
    for preset, pr in sorted(pre.items()):
        v1 = sorted([r for r in cur if r["preset"] == preset], key=lambda x: x["rep"])
        for p in SCORED:
            pv = pr["score"]["properties"][p]["verdict"]
            pre_cells.append(pv)
            cmp_rows.append({"preset": preset, "property": p, "pre_v1_0": pv,
                             "v1_0": [r["score"]["properties"][p]["verdict"] for r in v1]})
    if cmp_rows:
        out["pre_vs_v1_heldout"] = {"pre_v1_0": _agg(pre_cells), "cells": cmp_rows}
    return out


def _stats(xs: list) -> dict:
    return {"mean": round(statistics.mean(xs), 1), "min": min(xs), "max": max(xs)} if xs else {}


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def markdown(s: dict) -> str:
    L = ["# v1.0 evaluation summary (generated by scripts/analyze.py; do not edit by hand)", ""]
    for split, title in (("heldout", "HELD-OUT presets (headline)"), ("dev", "DEV presets")):
        if split not in s:
            continue
        d = s[split]
        o = d["overall"]
        L += [f"## {title}", "",
              f"All valid v1.0 scans: {o['cells']} cells; correct {o['correct']}, partial {o['partial']}, wrong "
              f"{o['wrong']}, no answer {o['no_answer']}. Coverage {_pct(o['coverage'])}, accuracy "
              f"{_pct(o['accuracy'])}, precision {_pct(o['precision_strict'])} strict / "
              f"{_pct(o['precision_half'])} with half credit.", "",
              f"Across {len(d['per_rep'])} repetitions (each rep = one scan of every preset): " + "; ".join(
                  f"{k} mean {_pct(v.get('mean'))} (min {_pct(v.get('min'))}, max {_pct(v.get('max'))})"
                  for k, v in d["spread"].items() if v) + ".", "",
              "| Property | correct | partial | wrong | no answer | coverage | precision strict | precision half |",
              "|---|---|---|---|---|---|---|---|"]
        for p, a in d["per_property"].items():
            L.append(f"| `{p}` | {a['correct']} | {a['partial']} | {a['wrong']} | {a['no_answer']} | {_pct(a['coverage'])} "
                     f"| {_pct(a['precision_strict'])} | {_pct(a['precision_half'])} |")
        L += ["", "| Preset | scans | correct | partial | wrong | no answer | accuracy per scan |", "|---|---|---|---|---|---|---|"]
        for p, a in d["per_preset"].items():
            L.append(f"| {p} | {a['reps']} | {a['correct']} | {a['partial']} | {a['wrong']} | {a['no_answer']} | "
                     f"{', '.join(_pct(x) for x in a['accuracy_per_rep'])} |")
        L += ["", f"Cells that flip between runs ({len(d['flips'])}): "
              + ("; ".join(f"{k}: {' / '.join(v)}" for k, v in d["flips"].items()) or "none") + ".", "",
              "| Confidence | answered | correct | partial | wrong | precision strict | note |", "|---|---|---|---|---|---|---|"]
        for b in d["confidence_bins"]:
            L.append(f"| {b['confidence']} | {b['answered']} | {b['correct']} | {b['partial']} | {b['wrong']} | "
                     f"{_pct(b['precision_strict'])} | {'too few to conclude anything' if b['too_few_to_conclude'] else ''} |")
        rq, wm = d["requests_per_scan"], d["wall_min_per_scan"]
        L += ["", f"Cost per scan: {rq.get('mean')} requests (min {rq.get('min')}, max {rq.get('max')}), "
              f"{wm.get('mean')} minutes (min {wm.get('min')}, max {wm.get('max')}); cache hits in total: "
              f"{d['cache_hits_total']}.", ""]
    if "pre_vs_v1_heldout" in s:
        c = s["pre_vs_v1_heldout"]
        o = c["pre_v1_0"]
        L += ["## pre-v1.0 vs v1.0 on the held-out presets", "",
              f"pre-v1.0 (one scan per preset): correct {o['correct']}, partial {o['partial']}, wrong {o['wrong']}, "
              f"no answer {o['no_answer']} of {o['cells']}; coverage {_pct(o['coverage'])}, accuracy {_pct(o['accuracy'])}, "
              f"precision {_pct(o['precision_strict'])}.", "",
              "| Preset | Property | pre-v1.0 | v1.0 (runs 1-3) |", "|---|---|---|---|"]
        for row in c["cells"]:
            L.append(f"| {row['preset']} | `{row['property']}` | {row['pre_v1_0']} | {' / '.join(row['v1_0'])} |")
        L.append("")
    if s.get("invalid_runs"):
        L += [f"Invalid runs (kept, excluded from the numbers): {', '.join(s['invalid_runs'])}.", ""]
    return "\n".join(L)


COLORS = {"correct": "#2e7d32", "partial": "#f9a825", "wrong": "#c62828", "no_answer": "#bdbdbd"}


def heatmap(s: dict, split: str) -> str:
    """Property x (preset, rep) grid of verdict colours, plain SVG (no dependencies)."""
    runs = sorted([r for r in s["runs"] if r["split"] == split and r["code"] == "v1.0" and r["valid"]],
                  key=lambda r: (r["preset"], r["rep"]))
    scores = {r["run_id"]: _read(RUNS_OUT / r["run_id"] / "score.json") for r in runs}
    cw, ch, left, top = 26, 22, 170, 70
    w, h = left + cw * len(runs) + 10, top + ch * len(SCORED) + 40
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="white"/>']
    for j, r in enumerate(runs):
        x = left + j * cw
        o.append(f'<text x="{x + cw / 2}" y="{top - 8}" transform="rotate(-60 {x + cw / 2} {top - 8})">{r["preset"]} #{r["rep"]}</text>')
        for i, p in enumerate(SCORED):
            v = scores[r["run_id"]]["properties"][p]["verdict"]
            o.append(f'<rect x="{x}" y="{top + i * ch}" width="{cw - 2}" height="{ch - 2}" fill="{COLORS[v]}"><title>{p}: {v}</title></rect>')
    for i, p in enumerate(SCORED):
        o.append(f'<text x="{left - 6}" y="{top + i * ch + 15}" text-anchor="end">{p}</text>')
    lx = left
    for v, c in COLORS.items():
        o.append(f'<rect x="{lx}" y="{h - 22}" width="12" height="12" fill="{c}"/><text x="{lx + 16}" y="{h - 12}">{v}</text>')
        lx += 90
    return "\n".join(o + ["</svg>"]) + "\n"


def write_summary() -> None:
    s = summary()
    (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.md").write_text(markdown(s), encoding="utf-8")
    for split in ("heldout", "dev"):
        if split in s:
            (OUT / f"heatmap_{split}.svg").write_text(heatmap(s, split), encoding="utf-8")
    print(f"wrote {OUT / 'summary.json'}, summary.md, heatmaps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=["collect", "score", "summary"])
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--heldout-dir", type=Path, default=None)
    a = ap.parse_args()
    if "collect" in a.stages:
        collect(a.runs_dir)
    if "score" in a.stages:
        do_score(a.heldout_dir)
    if "summary" in a.stages:
        write_summary()
