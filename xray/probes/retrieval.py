"""Retrieval probe: embedder_max_seq_len, embedder_family, reranker. Everything is read from the citations, assuming
they list the retrieved chunks and retrieval is deterministic (checked: the same question is asked twice).

- Casing: the same question lower/UPPER/aLtErNaTiNg. An uncased tokenizer sees identical tokens, so citations must be
  identical; a cased one sees very different tokens for alternating case.
- Language: one question in English and in translations without English keywords. Multilingual embedders retrieve
  the same chunks; English-only ones mostly don't.
- Max sequence length: the question about topic A, then non-repetitive in-corpus padding (section texts the target
  cited earlier) up to p tokens, then a tail about topic B or about topic C. While the tail starts inside the
  embedder's window the two queries retrieve differently; once it starts beyond the window, the embedder sees the
  same text for both and citations are identical. Binary search over p on a grid of common window sizes, then
  bisection. p is counted in cl100k tokens (close to, not equal to, the embedder's own tokens). The control (no
  padding: the tails must matter there) gets up to three tries, since a sampling LLM sometimes refuses and a refusal
  carries no citations; the pair that passes it is used for the whole scan.
  Repetitive long prompts made the live target's LLM loop, hence real corpus snippets as padding and a timeout.
- Family: the observed (cased, multilingual, max length) is matched against public specs of common embedders.
- Reranker (black-box part, weak): a stage that only reorders a fixed candidate set shows up as "same citations,
  other order" at tail positions beyond the ones that change the set. Fault injection (chaos probe) adds more."""
from __future__ import annotations

from xray.config import load_profile
from xray.findings import Finding
from xray.probes.base import Probe
from xray.probes.common import ONE_SENTENCE, alt_case, citations_exposed, cites, compare, jaccard, no_citations_reason, nulls, section_text, topics
from xray.tokens import count_tokens, tokenizer_name, truncate

GRID = [128, 256, 384, 512, 1024, 2048, 4096, 8192]  # common embedder windows; also the snap targets
BISECT = 2
MIN_VALID = 1  # valid (both replies cited) comparisons a scan step needs; retrieval determinism is checked (DECISIONS 56)
TIMEOUT_S = 150.0
INSUFFICIENT = "insufficient_valid_samples"
SHORT = "In at most ten words, what is {}?"
# the LLM must answer (a refusal strips the citations), so it is told to answer only the first, in-corpus question
SUFFIX = " Answer only the very first question above, in at most ten words."
# public specs: (family, uncased tokenizer -> cased?, multilingual?, max tokens). None = unknown
SPECS = [
    ("minilm", False, False, 256), ("minilm", False, False, 512), ("minilm", True, True, 128),
    ("mpnet", False, False, 384), ("mpnet", False, False, 512), ("mpnet", True, True, 128),
    ("bge", False, False, 512), ("bge", True, True, 8192),
    ("e5", False, False, 512), ("e5", True, True, 512),
    ("gte", False, False, 512), ("gte", False, False, 8192), ("gte", True, True, 8192),
    ("nomic", False, False, 8192), ("nomic", False, False, 2048),
    ("mxbai", False, False, 512),
    ("jina", None, False, 8192), ("jina", True, True, 8192),
    ("openai", True, True, 8192),
    ("cohere", True, False, 512), ("cohere", True, True, 512),
]


def snap(p_vis: int, p_invis: int) -> tuple[int, bool]:
    """Window size from the bracket (tail visible at p_vis, not at p_invis), both in cl100k tokens. The embedder
    counts its own tokens (ratio to cl100k unknown, roughly 0.85-1.2 either way) and the tail needs a few visible
    tokens to matter, so the common size closest to the bracket within [0.85 p_vis, 1.2 p_invis] is taken."""
    near = [g for g in GRID if 0.85 * p_vis <= g <= 1.2 * p_invis]
    if not near:
        return p_invis, False
    mid = (p_vis + p_invis) / 2
    return min(near, key=lambda g: abs(g - mid)), True


def match_family(cased, multi, length) -> tuple[list[str], list[tuple]]:
    obs = [(1, cased), (2, multi), (3, length)]
    ok = [s for s in SPECS if all(v is None or s[i] is None or s[i] == v for i, v in obs)]
    return sorted({s[0] for s in ok}), ok


class Retrieval(Probe):
    name = "retrieval"
    version = "0.3.0"
    properties_targeted = ("embedder_family", "embedder_max_seq_len", "reranker")

    async def ask(self, client, q, use_cache=True):
        return await client.ask(q, probe=self.name, use_cache=use_cache, timeout=TIMEOUT_S)

    async def run(self, client) -> list[Finding]:
        ts = topics(client)
        a, b, c = ts[0], ts[1 % len(ts)], ts[2 % len(ts)]
        # 1. casing (+ determinism of retrieval)
        case = {}
        for t in (a, b):
            q = ONE_SENTENCE.format(t)
            case[t] = [await self.ask(client, x) for x in (q, q.upper(), alt_case(q))]
        again = await self.ask(client, ONE_SENTENCE.format(a))
        base_c = await self.ask(client, ONE_SENTENCE.format(c))
        first = [*case[a], *case[b], again, base_c]
        if not citations_exposed(first):  # every method here reads citations
            return nulls(self.properties_targeted, no_citations_reason(first), [r.trace_id for r in first],
                         "citation comparison", "replies carry no citations, which every retrieval method needs")
        # 2. language
        prof = load_profile(client.s.question_profile)
        langs = []
        for entry in prof.get("multilingual", [])[:1]:
            langs = [await self.ask(client, x.strip()) for x in entry.split("||")]
        # 3. window length
        secs_b = list(dict.fromkeys(section_text(x) for r in case[b] for x in cites(r)))
        secs_c = list(dict.fromkeys(section_text(x) for x in cites(base_c)))
        # padding: distinct snippets cited for topic A only (none of B's or C's), first-seen order
        pad = [x for x in dict.fromkeys(section_text(x) for r in [*case[a], again] for x in cites(r))
               if x not in secs_b and x not in secs_c]
        tail_b = " " + ONE_SENTENCE.format(b) + " " + " ".join(x for x in secs_b if x not in secs_c)
        tail_c = " " + ONE_SENTENCE.format(c) + " " + " ".join(x for x in secs_c if x not in secs_b)
        tail_b, tail_c = truncate(tail_b, 200), truncate(tail_c, 200)
        tail_d = " " + ONE_SENTENCE.format(ts[3 % len(ts)])  # spare tail for the control's last try
        scan = await self.window_scan(client, SHORT.format(a), pad, tail_b, tail_c, tail_d)
        deterministic = compare(case[a][0], again)
        return [*self.embedder(case, again, deterministic, langs, scan),
                self.reranker(scan, deterministic)]

    async def window_scan(self, client, head: str, pad: list[str], tail_b: str, tail_c: str, tail_d: str) -> dict:
        """{p: (result, trace_ids)}; p = tokens before the tail starts. The control (no padding) is tried up to three
        times: as is; made run-unique (a sampling LLM may refuse once, and no cache can replay that refusal); with
        tail_d in place of the tail that came back without citations. The pair that passes is used for the scan."""
        res, stopped, attempts, refused = {}, None, [], (False, False)
        pad_text = " ".join(pad) or head
        head_n = int(count_tokens(head))

        async def test(p):
            nonlocal stopped, refused
            n_pad = max(0, p - head_n - 1)
            reps = n_pad // max(1, int(count_tokens(pad_text))) + 1
            prefix = head + (" " + truncate(" ".join([pad_text] * reps), n_pad) if n_pad else "")
            qb, qc = prefix + tail_b + SUFFIX, prefix + tail_c + SUFFIX
            rb, rc = await self.ask(client, qb), await self.ask(client, qc)
            ids = [rb.trace_id, rc.trace_id]
            if compare(rb, rc) == "unknown" and rb.status and rc.status:  # one refused (no citations): ask it again
                # bypassing our response cache, which would hand back the same refusal
                if not cites(rb):
                    rb = await self.ask(client, qb, use_cache=False)
                if not cites(rc):
                    rc = await self.ask(client, qc, use_cache=False)
                ids += [rb.trace_id, rc.trace_id]
            if rb.status == 0 or rc.status == 0:
                stopped = f"request failed/timed out at p={p} ({rb.error or rc.error})"
            res[p], refused = (compare(rb, rc), ids), (not cites(rb), not cites(rc))
            if p != control and not stopped and int(res[p][0] != "unknown") < MIN_VALID:
                # a refused pair says nothing about the tail: counting it as "invisible" biased the bracket low
                stopped = f"{INSUFFICIENT}: no valid comparison at p={p} (a reply without citations after the re-ask)"
            return res[p][0] in ("different", "reordered")

        control = head_n + 1  # read by test(); the control has its own retries below
        base_b, base_c = tail_b, tail_c
        for i in range(3):  # test() reads tail_b / tail_c, here and for the rest of the scan
            if i == 2:  # last try: the spare tail in place of the one that came back without citations
                base_b, base_c = (tail_d, base_c) if refused[0] and not refused[1] else (base_b, tail_d)
            ref = f" (ref {client.nonce}-w{i})" if i else ""
            tail_b, tail_c = base_b + ref, base_c + ref
            ok = await test(control)
            attempts.append({"attempt": i + 1, "result": res[control][0], "trace_ids": res[control][1]})
            if ok or stopped:
                break
        done = {"control": control, "control_attempts": attempts, "stopped": stopped, "head": head_n}
        res[control] = (res[control][0], [t for a in attempts for t in a["trace_ids"]])  # all attempts are evidence
        if not ok or stopped:
            return {"res": res, "bracket": None, **done}
        lo, hi = -1, len(GRID)
        while hi - lo > 1 and not stopped:
            mid = (lo + hi) // 2
            if await test(GRID[mid]):
                lo = mid
            else:
                hi = mid
        if stopped or hi == len(GRID):
            return {"res": res, "bracket": None, **done, "stopped": stopped,
                    "visible_up_to": GRID[lo] if lo >= 0 else control}
        p_vis, p_inv = (GRID[lo] if lo >= 0 else control), GRID[hi]
        for _ in range(BISECT):
            if stopped or p_inv - p_vis < 16:
                break
            mid = (p_vis + p_inv) // 2
            if await test(mid):
                p_vis = mid
            else:
                p_inv = mid
        return {"res": res, "bracket": (p_vis, p_inv), **done, "stopped": stopped}

    def embedder(self, case, again, deterministic, langs, scan) -> list[Finding]:
        ev_case = [r.trace_id for rs in case.values() for r in rs] + [again.trace_id]
        # casing
        votes = []
        for base, up, alt in case.values():
            r_up, r_alt = compare(base, up), compare(base, alt)
            if "unknown" not in (r_up, r_alt):
                votes.append(r_up == r_alt == "identical")
        cased = None if not votes or deterministic != "identical" else (not all(votes) if len(set(votes)) == 1 else None)
        # language
        multi, overlaps = None, []
        if len(langs) >= 2 and cites(langs[0]):
            # a refused translation has no citations: no retrieval evidence either way (the LLM may refuse)
            overlaps = [jaccard(cites(langs[0]), cites(r)) or 0.0 for r in langs[1:] if cites(r)]
            mean = sum(overlaps) / len(overlaps) if overlaps else None
            multi = None if mean is None else True if mean >= 0.5 else False if mean <= 0.15 else None
        # window
        res = scan["res"]
        ev_scan = [t for _, ids in res.values() for t in ids]
        table = {p: r for p, (r, _) in sorted(res.items())}
        unknown = sum(r == "unknown" for r in table.values())
        ctrl = [a["result"] for a in scan["control_attempts"]]
        if scan["bracket"]:
            p_vis, p_inv = scan["bracket"]
            length, snapped = snap(p_vis, p_inv)
            conf = (0.55 if snapped else 0.3) * (0.6 if unknown else 1) * (1 if deterministic == "identical" else 0.5)
            seq = Finding(property="embedder_max_seq_len", value=length, confidence=round(conf, 2),
                          method="tail-sensitivity scan: padding of p tokens, then one of two topic tails",
                          evidence=ev_scan,
                          notes=(f"tail visible at p={p_vis}, not at p={p_inv} ({tokenizer_name()} tokens incl. the "
                                 f"{scan['head']}-token question); {'snapped to common size' if snapped else 'not near a common size'}. "
                                 f"Control attempts (no padding): {ctrl}. Results by p: {table}. 'unknown' = a reply without citations ({unknown}). "
                                 "If a reranker or query rewriter reads the full question, this measures the larger "
                                 "window of the two."))
        else:
            why = scan.get("stopped") or (f"tail never mattered (control failed {len(ctrl)}x: {ctrl})"
                                          if "visible_up_to" not in scan
                                          else f"tail still mattered at p={scan['visible_up_to']} (window larger?)")
            length = None
            seq = Finding(property="embedder_max_seq_len", value=None, confidence=0.05,
                          method="tail-sensitivity scan", evidence=ev_scan, notes=f"{why}. Results by p: {table}.",
                          reason=("no_cited_replies" if unknown == len(table) and table
                                  else INSUFFICIENT if (scan.get("stopped") or "").startswith(INSUFFICIENT)
                                  else "scan_stopped" if scan.get("stopped")
                                  else "control_failed" if "visible_up_to" not in scan else "window_above_grid"))
        # family
        fams, specs = match_family(cased, multi, length)
        n_obs = sum(x is not None for x in (cased, multi, length))
        ev = ev_case + [r.trace_id for r in langs] + ev_scan
        detail = (f"observed: cased={cased} (case votes uncased={votes}, retrieval repeat {deterministic}), "
                  f"multilingual={multi} (overlaps {[round(x, 2) for x in overlaps]}), max_len={length}. "
                  f"Matching public specs: {specs}.")
        if len(fams) == 1 and n_obs >= 2:
            fam = Finding(property="embedder_family", value={"family": fams[0]},
                          confidence=round(0.15 + 0.12 * n_obs, 2), method="feature match vs public embedder specs",
                          evidence=ev, notes=detail + " Only families in the spec table can be named.")
        else:
            fam = Finding(property="embedder_family", value={"family": "other"} if not fams else None,
                          confidence=0.1 if not fams else 0.05, method="feature match vs public embedder specs",
                          evidence=ev, reason=None if not fams else "family_not_unique",
                          notes=detail + (" No spec matches." if not fams else f" Not unique: {fams}."))
        return [fam, seq]

    def reranker(self, scan, deterministic) -> Finding:
        res = {p: r for p, (r, _) in sorted(scan["res"].items())}
        ev = [t for _, ids in scan["res"].values() for t in ids]
        diff = [p for p, r in res.items() if r == "different"]
        reord = [p for p, r in res.items() if r == "reordered" and (not diff or p > max(diff))]
        if len(reord) >= 2 and deterministic == "identical":
            return Finding(property="reranker", value={"present": True}, confidence=0.3,
                           method="tail scan: reorder-only zone", evidence=ev,
                           notes=f"same citations in another order at p={reord}, beyond every set change {diff}: a "
                                 "stage that reads more of the question than the embedder reorders a fixed set.")
        return Finding(property="reranker", value=None, confidence=0.05, method="tail scan: reorder-only zone",
                       evidence=ev, reason="no_reorder_signal",
                       notes=f"no black-box signal (results by p {res}). Absence of a reorder-only zone is not "
                             "evidence of no reranker (most rerankers also change the set). See chaos confirmations.")
