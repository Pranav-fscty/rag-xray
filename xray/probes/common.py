"""Helpers shared by the phase-B probes (no Probe subclass here, so nothing is registered)."""
from __future__ import annotations

import re

from xray.config import load_profile

ONE_SENTENCE = "In one sentence, what is {}?"


def topics(client) -> list[str]:
    prof = load_profile(client.s.question_profile)
    if not prof.get("topics"):
        raise ValueError(f"question profile {client.s.question_profile!r} has no `topics` list (needed by phase-B probes)")
    return prof["topics"]


def cites(r) -> list[tuple]:
    """Ordered citation identities of a reply: (source, section) when present, else the whole citation as JSON-ish."""
    out = []
    for c in (r.citations or []) if r.ok else []:
        if isinstance(c, dict):
            out.append(tuple(str(c.get(k)) for k in sorted(c)))
        else:
            out.append((str(c),))
    return out


def citations_exposed(resps) -> bool | None:
    """True: some successful reply carried a citation list (an empty one counts); False: successful replies, none
    with a citations field (the target doesn't expose them); None: no successful reply."""
    ok = [r for r in resps if r.ok]
    return None if not ok else any(r.citations is not None for r in ok)


def no_citations_reason(resps) -> str:
    return {False: "target_returns_no_citations", None: "no_successful_replies"}.get(citations_exposed(resps),
                                                                                    "no_cited_replies")


def nulls(props, reason: str, ev: list[str], method: str, notes: str) -> list:
    """One null finding per property, all with the same reason (a probe whose input isn't available)."""
    from xray.findings import Finding
    return [Finding(property=p, value=None, confidence=0, method=method, evidence=ev, reason=reason, notes=notes)
            for p in props]


def section_text(c: tuple) -> str:
    """The longest field of a citation identity: for {source, section} replies that is usually the section."""
    return max(c, key=len)


def compare(a, b) -> str:
    """identical | reordered (same citations, other order) | different | unknown (a reply failed or has no
    citations: refusals carry none, so they say nothing about retrieval)."""
    ca, cb = cites(a), cites(b)
    if not (ca and cb):
        return "unknown"
    if ca == cb:
        return "identical"
    return "reordered" if sorted(ca) == sorted(cb) else "different"


def jaccard(a: list, b: list) -> float | None:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else None


def alt_case(s: str) -> str:
    """aLtErNaTiNg case over letters: the same tokens for an uncased tokenizer, very different ones for a cased one."""
    out, i = [], 0
    for ch in s:
        if ch.isalpha():
            out.append(ch.upper() if i % 2 else ch.lower())
            i += 1
        else:
            out.append(ch)
    return "".join(out)


def norm_words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())
