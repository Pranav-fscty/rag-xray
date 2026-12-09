"""Finding / Report models."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Property = Literal["llm", "embedder_family", "embedder_max_seq_len", "top_k", "chunk_size", "reranker",
                   "out_of_corpus_behavior", "latency_profile",
                   "determinism"]  # added: not in the original list, but the baseline probe has to report it somewhere


class Finding(BaseModel):
    property: Property
    value: Any
    confidence: float = Field(ge=0, le=1)  # uncalibrated heuristic score, not a probability (see Report)
    method: str
    evidence: list[str]       # trace_ids
    notes: str = ""
    # machine-readable why, required when `value` is null or the answer has a null part (e.g. "no_citations",
    # "size_b:no_hardware"); None when the value is complete
    reason: str | None = None
    # fault-injection results bearing on this guess: {"fault_id", "outcome": confirmed|ruled_out|inconclusive, "detail"}
    confirmations: list[dict] = []
    # other probes' findings for the same property, kept as evidence when merge_duplicates picked this one
    supporting: list[dict] = []


def merge_duplicates(findings: list[Finding]) -> list[Finding]:
    """One finding per property, picked by the scorer's rule (highest confidence; the first one on ties); the others
    are listed under `supporting` (DECISIONS 75). Order: the kept findings' original order."""
    keep: dict[str, Finding] = {}
    for f in findings:
        if f.property not in keep or f.confidence > keep[f.property].confidence:
            keep[f.property] = f
    out = []
    for f in findings:
        k = keep[f.property]
        if k is f:
            out.append(f)
    for f in findings:
        k = keep[f.property]
        if k is not f:
            k.supporting = [*k.supporting, {"value": f.value, "confidence": f.confidence, "method": f.method,
                                            "reason": f.reason, "evidence": f.evidence, "notes": f.notes,
                                            "confirmations": f.confirmations}]
    return out


class Report(BaseModel):
    target: str
    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    replay_of: str | None = None
    findings: list[Finding] = []
    probe_versions: dict[str, str] = {}
    confidence_scale: str = "uncalibrated: heuristic 0-1 scores, not probabilities; not yet checked against ground truth"

    def save(self, run_dir: Path) -> Path:
        out = run_dir / "report.json"
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out
