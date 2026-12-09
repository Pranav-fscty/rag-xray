"""Helpers for probes that read the operator's `corpus_dir` (a local copy of the target's public documents). No Probe
subclass here. DECISIONS 55 (chunk size from repeated sections).

A citation is located by its file name (`source`) and its label (`section`), which on {source, section} targets is
a markdown heading line or the chunk's first ~130 characters."""
from __future__ import annotations

import functools
import re
from pathlib import Path

from xray.tokens import count_tokens

PREFIX_MIN = 60       # labels are cut at ~130 chars: a label this long may match the start of a longer line
HEADING = re.compile(r"^\s*#{1,6}\s+")


def _norm(s: str) -> str:
    return " ".join(s.split())


@functools.lru_cache(maxsize=8)
def _files(corpus_dir: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for p in sorted(Path(corpus_dir).rglob("*")):
        if p.is_file():
            out.setdefault(p.name, []).append(p)
    return out


@functools.lru_cache(maxsize=64)
def _lines(path: str) -> tuple[list[str], list[bool]]:
    """(lines with heading marks stripped and whitespace normalized, is-heading flags)."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    return [_norm(HEADING.sub("", x).strip("*_ ")) for x in raw], [bool(HEADING.match(x)) for x in raw]


def locate(corpus_dir: Path, source: str, label: str) -> tuple[str, int] | None:
    """(file, line index) of the one line equal to the label (or starting with it, for a long label), else None."""
    files = _files(str(corpus_dir)).get(source, [])
    lab = _norm(label)
    if len(files) != 1 or not lab:
        return None
    lines, _ = _lines(str(files[0]))
    hits = [i for i, x in enumerate(lines) if x == lab or (len(lab) >= PREFIX_MIN and x.startswith(lab))]
    return (str(files[0]), hits[0]) if len(hits) == 1 else None


def section_tokens(loc: tuple[str, int]) -> int | None:
    """cl100k tokens from a heading line to the next heading line; None if the located line isn't a heading."""
    lines, heads = _lines(loc[0])
    if not heads[loc[1]]:
        return None
    end = next((j for j in range(loc[1] + 1, len(lines)) if heads[j]), len(lines))
    return int(count_tokens(" ".join(x for x in lines[loc[1]:end] if x)))
