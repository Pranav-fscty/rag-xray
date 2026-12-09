"""TargetAdapter: question -> HTTP request, raw reply -> answer / citations. Driven only by AdapterConfig."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from xray.config import AdapterConfig

ANSWER_KEYS = ("answer", "response", "output", "result", "text", "content", "message")
CITATION_KEYS = ("citations", "sources", "source_documents", "references", "documents", "context")
STREAM_TEXT_KEYS = ("delta", "token", "text", "content", "answer", "response", "output", "message")


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def set_path(obj: dict, path: str, value: Any) -> None:
    *head, last = path.split(".")
    for part in head:
        obj = obj.setdefault(part, {})
    obj[last] = value


def _first_key(raw: Any, keys: tuple[str, ...], typ: type, prefix: str = "", depth: int = 0) -> str | None:
    """Dotted path of the first `typ` value under a well-known key, searching nested dicts up to 3 levels."""
    if not isinstance(raw, dict) or depth > 2:
        return None
    for k in keys:
        if isinstance(raw.get(k), typ):
            return prefix + k
    for k, v in raw.items():
        if p := _first_key(v, keys, typ, f"{prefix}{k}.", depth + 1):
            return p
    return None


@dataclass
class Extracted:
    answer: str | None
    citations: list | None
    answer_path: str | None      # the path actually used (configured or auto-detected)
    citations_path: str | None


class TargetAdapter:
    def __init__(self, cfg: AdapterConfig):
        self.cfg = cfg

    def fingerprint(self) -> str:
        """Hash of the request-side config only, so changing answer_path doesn't invalidate the cache."""
        req = self.cfg.model_dump(include={"ask_method", "ask_path", "question_field", "extra_body"})
        return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:16]

    def build_request(self, question: str) -> tuple[str, str, dict]:
        body = copy.deepcopy(self.cfg.extra_body)
        set_path(body, self.cfg.question_field, question)
        return self.cfg.ask_method.upper(), self.cfg.ask_path, body

    def extract_stream(self, events: list) -> Extracted:
        """Streamed reply: answer = concatenated text pieces of all events; citations = last event that has them.
        shortcut: assumes each event carries a delta; a target that re-sends the cumulative text would be duplicated."""
        sp = self.cfg.stream_text_path
        answer = "".join(_event_text(ev, sp) for ev in events)
        for ev in reversed(events):
            cp = self.cfg.citations_path or _first_key(ev, CITATION_KEYS, list)
            if isinstance(cits := _try_get(ev, cp), list):
                return Extracted(answer, self._ids(cits), sp, cp)
        return Extracted(answer, None, sp, None)

    def extract(self, raw: Any) -> Extracted:
        if isinstance(raw, str):  # non-JSON (or streamed) body: the whole text is the answer
            return Extracted(raw, None, None, None)
        ap = self.cfg.answer_path or _first_key(raw, ANSWER_KEYS, str)
        cp = self.cfg.citations_path or _first_key(raw, CITATION_KEYS, list)
        answer, cits = _try_get(raw, ap), _try_get(raw, cp)
        if answer is not None and not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False)
        return Extracted(answer, self._ids(cits) if isinstance(cits, list) else None, ap, cp)

    def _ids(self, cits: list) -> list:
        """Citation identities: dict citations cut down to citation_id_fields (missing keys become None)."""
        keep = self.cfg.citation_id_fields
        return [{k: c.get(k) for k in keep} if keep and isinstance(c, dict) else c for c in cits]


def _try_get(raw: Any, path: str | None) -> Any:
    if path is None:
        return None
    try:
        return get_path(raw, path)
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def stream_events(body: str, content_type: str) -> list:
    """SSE `data:` payloads (one per event, multi-line data joined) or NDJSON lines, JSON-decoded when possible."""
    if "event-stream" in content_type:
        datas = []
        for block in re.split(r"\r?\n\r?\n", body):
            lines = [ln[5:].removeprefix(" ") for ln in block.splitlines() if ln.startswith("data:")]
            if lines:
                datas.append("\n".join(lines))
    else:
        datas = [ln for ln in body.splitlines() if ln.strip()]
    out = []
    for d in datas:
        if d.strip() == "[DONE]":
            continue
        try:
            out.append(json.loads(d))
        except ValueError:
            out.append(d)
    return out


def _event_text(ev: Any, path: str | None) -> str:
    if isinstance(ev, str):
        return ev
    if not isinstance(ev, dict):  # a bare JSON number/bool token
        return "" if ev is None else str(ev)
    if path is None and isinstance(ev.get("choices"), list) and ev["choices"]:
        ev = ev["choices"][0]  # OpenAI-style chunk: choices[0].delta.content
    v = _try_get(ev, path or _first_key(ev, STREAM_TEXT_KEYS, str))
    return v if isinstance(v, str) else ""
