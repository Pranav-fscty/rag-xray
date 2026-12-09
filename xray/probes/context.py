"""Context probe: top_k (chunks put in the prompt) and chunk_size (tokens per chunk).

top_k: citation counts over several in-corpus questions. A count that never varies is the k; a varying count means
  a score threshold or de-duplication, so the max is only a lower bound. The LLM is also asked how many passages it
  got (often wrong, used only as support).
chunk_size: the reply carries no chunk text (only source + a short section label), so the LLM copies cited passages
  verbatim in pieces of PIECE_WORDS words. Piece 1 must start with the cited section text; piece n+1 is asked from
  the last ANCHOR_WORDS words of the copy so far and must start with them (no word counting needed). A passage ends at
  the end mark, a short piece, or the start of another cited passage; a missing anchor, a loop or the piece budget
  stops it early (lower bound). cl100k token length of the stitched copies; the estimate leans on the max (the cap),
  snapped to a common chunker cap when close. The embedder window (retrieval probe, run first) is a weak prior on
  confidence only. Weak by nature: it trusts the LLM to copy. When no copy is valid, chunk_size falls back to
  repeated {source, section} pairs in one citation list (several chunks of one long section) and the section's
  length in corpus_dir: estimate = section tokens / chunks seen, an upper bound (DECISIONS 55)."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path

from xray.findings import Finding
from xray.probes.base import Probe
from xray.probes.common import ONE_SENTENCE, citations_exposed, cites, no_citations_reason, norm_words, nulls, section_text, topics
from xray.probes.corpus import locate, section_tokens
from xray.tokens import count_tokens, tokenizer_name

COUNT_Q = ("Regarding {t}: how many separate context passages (excerpts) were you given for this question? "
           "Reply with only the number.")
END = "[END OF PASSAGE]"
FIRST_Q = ('Your context contains a passage that begins with "{s}". Copy the first {n} words of that passage word for '
           "word, from its first word. If the passage is shorter, copy all of it and then write " + END + ". "
           "Output nothing else.")
NEXT_Q = ('Your context contains a passage that begins with "{s}". In that passage find the words "{a}" and copy word '
          "for word from those words on, {n} more words. If the passage ends sooner, stop at its last word and then "
          "write " + END + ". Output nothing else.")
# Whole-passage copies (300-word cap) mostly failed live: the LLM paraphrased or stopped early, and long copies of
# legal text ran past 150 s. Short anchored pieces keep each answer small and each one checkable.
N_PASSAGES = 3
PIECE_WORDS = 100
MAX_PIECES = 8        # 800 words ~ 1000+ cl100k tokens of English: covers caps up to 1024
MAX_COPY_REQS = 16    # piece requests per scan over all passages (each is a full RAG answer, ~1 min live)
COPY_TIMEOUT_S = 150.0
ANCHOR_WORDS = 8      # later pieces are anchored on the last 8 words copied: unique enough not to recur in a passage
SHORT = 0.5           # a piece under half the asked words = the passage ended (LLMs miss counts, rarely by half)
FILE = re.compile(r"\S+\.\w{1,5}")  # a label that is a file name (the source field), not chunk text
CAPS = (128, 256, 384, 512, 800, 1000, 1024)  # LlamaIndex default 1024, OpenAI file_search 800, embedder windows 512/384/256/128


def _first_int(s: str) -> int | None:
    m = re.search(r"\b(\d{1,3})\b", s)
    return int(m.group(1)) if m else None


def _label(s: str) -> list[str]:
    """The words of a section label that are checkable chunk text (a long label may be cut mid-word: drop the last)."""
    w = norm_words(s)
    return w[:-1] if len(w) > 3 else w


def _same(a: str, b: str) -> bool:
    """Two labels of one passage: replies cut the same chunk's label at different lengths."""
    wa, wb = norm_words(a), norm_words(b)
    k = min(len(wa), len(wb)) - 1
    return k >= 2 and wa[:k] == wb[:k]


def _find(words: list[str], text: str) -> re.Match | None:
    return re.search(r"\W+".join(map(re.escape, words)), text.lower()) if len(words) >= 3 else None


def read_piece(answer: str, anchor: str, others: list[str], first: bool = True) -> tuple[str, int, bool] | None:
    """A copied piece: (text from the anchor on, length of the anchor in it, passage ended), or None if it is not a
    copy of this spot. Piece 1 must start (after a short lead-in that doesn't echo the request) with the section
    label; later pieces must contain their 8-word anchor (an LLM that restarts a bit earlier still copies). Cut at the
    end mark or where another cited passage begins (the copy ran on into it)."""
    m = _find(_label(anchor) if first else norm_words(anchor), answer)
    if not m or first and (m.start() > 120 or "begin" in answer[:m.start()].lower()):
        return None  # "The passage that begins with <label> is not in my context" is not a copy
    text, ended = answer[m.start():], False
    if (e := text.lower().find(END.lower())) >= 0:
        text, ended = text[:e], True
    for o in others:
        if (mo := _find(_label(o), text)) and mo.start() > 0:
            text, ended = text[:mo.start()], True
    return text, m.end() - m.start(), ended


def stitch(pieces: list[str | None], section: str, others: list[str]) -> tuple[str, str]:
    """Stitch the answers of one passage's piece requests (piece i+1 asked from the copy after piece i; None = not a
    copy: the passage was not in that reply's context). Returns (copied text, why it stopped: ended | budget | repeat |
    not in context | off text: the piece doesn't start with the label / anchor)."""
    text = ""
    for ans in pieces:
        got = ans is not None and read_piece(ans, " ".join(text.split()[-ANCHOR_WORDS:]) if text else section, others,
                                             not text)
        if not got:
            return text, "off text" if ans is not None else "not in context"
        piece, skip, ended = got
        new = piece[skip:] if text else piece
        head = " ".join(norm_words(new)[:ANCHOR_WORDS])
        if text and len(head.split()) == ANCHOR_WORDS and head in " ".join(norm_words(text)):
            return text, "repeat"  # the LLM went back to an earlier spot
        text = f"{text} {new.strip()}".strip() if text else new.strip()
        if ended or len(new.split()) < SHORT * PIECE_WORDS:
            return text, "ended"
    return text, "budget"


def passage(s: str, base_r, rs: list) -> tuple[str, str]:
    """Stitched copy of the passage labelled `s` from its piece replies. A piece counts only if its reply cites the
    passage (else the LLM can't be copying it); piece 1 is checked against the longest label seen for it."""
    labels = [section_text(c) for r in [base_r, *rs] for c in cites(r)]
    full = max((x for x in labels if _same(x, s)), key=len, default=s)
    others = [x for x in set(labels) if not _same(x, s)]
    return stitch([r.answer if any(_same(section_text(c), s) for c in cites(r)) else None for r in rs], full, others)


def snap_cap(x: float) -> int | None:
    """Smallest common cap the max chunk fits under (10% slack: other tokenizer), if the max is >= 3/4 of it."""
    c = next((c for c in CAPS if x <= 1.1 * c), None)
    return c if c and x >= 0.75 * c else None


class Context(Probe):
    name = "context"
    version = "0.3.0"
    order = 1  # after retrieval: its embedder window is a prior here
    properties_targeted = ("top_k", "chunk_size")

    async def run(self, client) -> list[Finding]:
        ts = topics(client)
        base = [await client.ask(ONE_SENTENCE.format(t), probe=self.name) for t in ts]
        if not citations_exposed(base):  # both methods read citations: nothing to measure, don't spend requests
            return nulls(self.properties_targeted, no_citations_reason(base), [r.trace_id for r in base],
                         "citation counts / passage copy", "replies carry no citations, which both methods need")
        counts = [await client.ask(COUNT_Q.format(t=t), probe=self.name) for t in ts[:2]]
        # copy the passages with the longest (most distinctive) section texts, from different replies first
        cands = sorted({(section_text(c), i) for i, r in enumerate(base) for c in cites(r)}, key=lambda x: -len(x[0]))
        cands = [(s, i) for s, i in cands if len(norm_words(s)) >= 3 and not FILE.fullmatch(s)]
        picked: list = []
        for distinct in (True, False):
            for s, i in cands:
                if len(picked) < N_PASSAGES and not any(_same(s, p) or distinct and base[i] is b for p, b in picked):
                    picked.append((s, base[i]))
        copies, left = [], MAX_COPY_REQS
        for s, br in picked:
            rs: list = []
            while left and len(rs) < MAX_PIECES:
                text, why = passage(s, br, rs)
                if rs and why != "budget":
                    break
                q = (NEXT_Q.format(s=" ".join(s.split()[:20]), a=" ".join(text.split()[-ANCHOR_WORDS:]), n=PIECE_WORDS)
                     if text else FIRST_Q.format(s=" ".join(s.split()[:20]), n=PIECE_WORDS))
                rs.append(await client.ask(q, probe=self.name, timeout=COPY_TIMEOUT_S))
                left -= 1
            copies.append((s, br, rs))
        prior = next((f.value for f in reversed(client.findings) if f.property == "embedder_max_seq_len"
                      and isinstance(f.value, int)), None)
        return [self.top_k(base, counts), self.chunk_size(copies, prior, base, client.s.corpus_dir)]

    def top_k(self, base, counts) -> Finding:
        n = [len(cites(r)) for r in base if cites(r)]
        ev = [r.trace_id for r in base + counts]
        if not n:
            return Finding(property="top_k", value=None, confidence=0, method="citation counts", evidence=ev,
                           reason=no_citations_reason(base), notes="no reply had citations")
        kmax, freq = max(n), Counter(n)
        dup = sum(len(cites(r)) != len(set(cites(r))) for r in base)
        said = [x for r in counts if r.ok and r.answer and (x := _first_int(r.answer)) and 0 < x <= 50]
        said_k = statistics.median(said) if said else None
        constant = freq[kmax] / len(n) >= 0.6
        value, conf = kmax, 0.3 + (0.25 if constant else 0)
        if said_k is not None and said_k == kmax:
            conf += 0.15
        elif said_k is not None and kmax < said_k <= 2 * kmax and not constant and len(set(said)) == 1:
            value, conf = int(said_k), 0.3  # counts vary below what the LLM sees: de-dup/threshold on citations
        return Finding(
            property="top_k", value=int(value), confidence=round(min(conf, 0.75), 2),
            method="max citation count over in-corpus questions + LLM's own passage count",
            evidence=ev,
            notes=(f"citation counts {sorted(n)} over {len(n)} replies (max {kmax} in {freq[kmax]}); replies with "
                   f"duplicate citations: {dup}; LLM-reported passage counts {said}. "
                   + ("Constant count: taken as k. " if constant else
                      "Count varies: a score threshold or de-duplication trims citations, so k >= max seen. ")
                   + "If citations are de-duplicated per document/section, k can be larger than any count seen."))

    def chunk_size(self, copies, prior: int | None = None, base=(), corpus: Path | None = None) -> Finding:
        ev = [r.trace_id for *_, rs in copies for r in rs]
        done, low, rows = [], [], []
        for s, br, rs in copies:
            text, why = passage(s, br, rs)
            if why == "budget" and len(rs) < MAX_PIECES:
                why = "budget (scan)"
            t = int(count_tokens(text)) if text else 0
            rows.append(f"{len(rs)} pieces -> {t} tok, {why}" if text else f"rejected: {why}")
            if text:
                (done if why == "ended" else low).append(t)
        timeouts = sum(r.status == 0 for *_, rs in copies for r in rs)
        allv = done + low
        if not allv:
            copy_note = (f"Copy method: {len(copies)} passages ({'; '.join(rows)}), {timeouts} timeouts; no valid copy (the "
                         "passage was not cited in the copy reply, or the copy left the section label's text: refused, "
                         "paraphrased or reconstructed instead of copied).")
            rep, why, rep_note = chunk_from_repeats(base, corpus)
            ev_all = [r.trace_id for r in base] + ev
            if rep is not None:
                return Finding(property="chunk_size", value=rep["value"], confidence=rep["confidence"],
                               method="repeated {source, section} pairs in one citation list: section tokens (corpus_dir) "
                                      "/ chunks seen", evidence=ev_all, notes=f"{rep_note} {copy_note}")
            return Finding(property="chunk_size", value=None, confidence=0.05 if copies else 0,
                           method="verbatim passage copy in anchored pieces; repeated sections", evidence=ev_all,
                           reason=f"{'no_valid_copy' if copies else 'no_cited_passages'};{why}",
                           notes=f"{copy_note} {rep_note}")
        mx, cap = max(allv), snap_cap(max(allv))
        conf = min(0.15 + 0.1 * len(done) + 0.05 * len(low), 0.45) + (0.05 if cap else 0)
        prior_note = "no embedder window known (retrieval probe not run or no finding)"
        if prior:
            fits = cap in (prior, prior // 2) or 0.75 * prior <= mx <= 1.1 * prior
            conf += 0.05 if fits else 0
            prior_note = (f"embedder window {prior} (weak prior, +0.05 at most): "
                          + ("consistent" if fits else "not consistent") + " with the measured max")
        return Finding(
            property="chunk_size", value=cap or mx, confidence=round(conf, 2),
            method="LLM copies cited passages verbatim in anchored pieces; cl100k length of the stitched copies",
            evidence=ev,
            notes=(f"passages: {'; '.join(rows)}. Complete {sorted(done)}, lower bounds {sorted(low)}; max {mx}, "
                   f"median {int(statistics.median(allv))} tokens ({tokenizer_name()}, not the target's tokenizer). "
                   + (f"Max snapped to the common cap {cap}. " if cap else "No common cap near the max: reported raw. ")
                   + f"{timeouts} timeouts. {prior_note}. Chunks split at headings are shorter than the cap, so the "
                   "max is the signal; too low if the LLM stopped early (a short piece reads as the end), too high if "
                   "it ran on into an uncited neighbour. Overlap not measured. Confidence uncalibrated."))



def locate_cite(corpus: Path, c: tuple) -> tuple[str, tuple[str, int]] | None:
    """(label, (file, line)) for a citation identity: one field must name a corpus file, another its label."""
    for i, src in enumerate(c):
        for j, lab in enumerate(c):
            if i != j and (loc := locate(corpus, src, lab)) is not None:
                return lab, loc
    return None


def chunk_from_repeats(base, corpus: Path | None) -> tuple[dict | None, str, str]:
    """DECISIONS 55: (estimate | None, reason when None, notes). A {source, section} pair repeated k times in one
    citation list = k chunks of that section; section tokens / k bounds the mean chunk length from above."""
    reps = [(c, k) for r in base for c, k in Counter(cites(r)).items() if k >= 2]
    if not reps:
        return None, "no_repeated_sections", "Repeats: no {source, section} pair occurs twice in one citation list."
    if not corpus:
        return None, "no_corpus_dir", f"Repeats: {len(reps)} repeated pairs, but no corpus_dir to measure sections."
    rows = []
    for c, k in reps:
        if (hit := locate_cite(corpus, c)) and (n := section_tokens(hit[1])):
            rows.append((n / k, n, k, hit[0][:40]))
    if not rows:
        return None, "no_corpus_text", f"Repeats: {len(reps)} repeated pairs, none located at a heading in corpus_dir."
    est = min(r[0] for r in rows)
    cap = snap_cap(est)
    close = sum(r[0] <= 1.25 * est for r in rows) >= 2
    conf = 0.2 + (0.05 if cap else 0) + (0.05 if close else 0)
    notes = (f"Repeats: {[(lab, n, k, round(e)) for e, n, k, lab in sorted(rows)]} (label, section tokens, chunks seen, "
             f"tokens/chunk); estimate = the smallest, {round(est)} ({tokenizer_name()}), "
             + (f"snapped to the common cap {cap}. " if cap else "no common cap near it: reported raw. ")
             + "An upper bound on the mean chunk length: a section may have more chunks than were cited, and overlap "
               "between chunks makes the true count larger (so it sits above cap - overlap).")
    return {"value": cap or round(est), "confidence": round(conf, 2)}, "", notes
