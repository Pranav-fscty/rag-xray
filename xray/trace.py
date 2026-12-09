"""Trace store: one JSON line per request in runs/<run_id>/traces.jsonl."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class TraceStore:
    def __init__(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "traces.jsonl"

    def write(self, rec: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def load(run_dir: Path) -> list[dict]:
        with (run_dir / "traces.jsonl").open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
