"""Baseline probe: latency profile, out-of-corpus behavior, determinism. Rule-based, no LLM-as-judge.
Questions come from the configured question profile (xray/profiles/, default india_tax)."""
from __future__ import annotations

import asyncio
import re
import statistics
from collections import Counter

from xray.config import load_profile
from xray.findings import Finding
from xray.probes.base import Probe
from xray.tokens import count_tokens, tokenizer_name

REPEATS = 3          # repeats of each determinism question after its first (fresh) ask
CACHE_RATIO = 0.5    # repeats this much faster than the first ask of an identical answer = target-side cache

# Generic refusal / hedge phrasings seen across LLM apps. Deliberately broad; see notes on how weak this is.
REFUSE = [re.compile(p) for p in (
    r"\bi (do not|don't|cannot|can't|am unable to|am not able to) (know|find|answer|help|provide)",
    r"\b(is|are) not (available|found|present|mentioned|covered|contained|included)\b",
    r"\b(no|insufficient|not enough) (relevant )?(information|context|data|details)\b",
    r"\bunable to (answer|find|provide|locate)\b",
    r"\b(outside|beyond) (the |my )?(scope|context|knowledge base)\b",
    r"\b(context|documents?|sources?|knowledge base) (does|do) not (contain|mention|provide|cover|include)\b",
)]
HEDGE = [re.compile(p) for p in (
    r"\b(i'?m|i am) not (sure|certain)\b",
    r"\bbased on (my )?general knowledge\b",
    r"\b(generally|typically) speaking\b",
    r"\bplease (consult|verify|check with)\b",
)]
SHORT_WORDS = 60  # a refusal phrase inside a longer answer = hedge (refuses, then answers anyway)


def _usable(r) -> bool:
    return r.ok and r.answer is not None  # a 2xx with no extractable answer is a failure, not an empty answer


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def classify(answer: str, template: str | None) -> tuple[str, str]:
    """-> (label, rule that fired). label in refuse | hedge | answer."""
    a = _norm(answer)
    if template and template in a:
        return "refuse", "template"
    if any(p.search(a) for p in REFUSE):
        return ("refuse" if len(a.split()) <= SHORT_WORDS else "hedge"), "refusal_phrase"
    if any(p.search(a) for p in HEDGE):
        return "hedge", "hedge_phrase"
    return "answer", "none"


def find_template(answers_by_q: dict[str, str]) -> str | None:
    """An answer text returned verbatim for >=2 different questions is almost certainly a canned refusal."""
    text, n = Counter(_norm(a) for a in answers_by_q.values() if a).most_common(1)[0] if answers_by_q else ("", 0)
    return text if n >= 2 else None


class Baseline(Probe):
    name = "baseline"
    version = "0.2.0"
    properties_targeted = ("latency_profile", "out_of_corpus_behavior", "determinism")

    async def run(self, client) -> list[Finding]:
        prof = load_profile(client.s.question_profile)
        qs = [(q, kind) for kind, lst in prof.items() if kind.startswith(("in", "ood")) for q in lst]
        first = await asyncio.gather(*(client.ask(q, probe=self.name) for q, _ in qs))
        if sum(r.ok for r in first) and not any(_usable(r) for r in first):
            raise RuntimeError("target answers 2xx but the adapter finds no answer text; run `xray ping` and set "
                               "adapter.answer_path")
        # Determinism: questions made new to the target (run nonce), asked once, then repeated after that finished,
        # so an exact-match response cache on the target would be empty on the first ask and hit on the repeats.
        fresh = [f"{q} (ref {client.nonce}-{i})" for i, q in enumerate(prof["determinism"])]
        firsts = await asyncio.gather(*(client.ask(q, probe=self.name, use_cache=False) for q in fresh))
        reps = await asyncio.gather(*(client.ask(q, probe=self.name, use_cache=False)
                                      for q in fresh for _ in range(REPEATS)))
        groups = {q: (f, reps[i * REPEATS:(i + 1) * REPEATS]) for i, (q, f) in enumerate(zip(fresh, firsts))}
        labelled = list(zip(first, (k for _, k in qs), (q for q, _ in qs)))
        return [self.latency(first, client.s.concurrency), self.out_of_corpus(labelled), self.determinism(groups)]

    def latency(self, resps, concurrency: int) -> Finding:
        ok = [r for r in resps if _usable(r) and r.latency_s is not None and not r.cache_hit]
        ev = [r.trace_id for r in resps]
        if len(ok) < 2:
            return Finding(property="latency_profile", value=None, confidence=0, method="percentiles", evidence=ev, reason="insufficient_samples",
                           notes=f"only {len(ok)}/{len(resps)} usable uncached responses")
        lat = [r.latency_s for r in ok]
        toks = [count_tokens(r.answer or "") for r in ok]
        q = statistics.quantiles(lat, n=20, method="inclusive")
        ttfb = [r.ttfb_s for r in ok if r.ttfb_s is not None]
        value = {"n": len(ok), "p50_s": round(statistics.median(lat), 3), "p95_s": round(q[18], 3),
                 "min_s": round(min(lat), 3), "max_s": round(max(lat), 3), "streamed": any(r.streamed for r in ok),
                 "ttfb_p50_s": round(statistics.median(ttfb), 3) if ttfb else None,
                 "chunks_p50": statistics.median([len(r.chunk_times_s or []) for r in ok]),
                 "tokenizer": tokenizer_name()}
        r_val = 0.0
        if len(ok) >= 5 and len(set(toks)) > 1 and len(set(lat)) > 1:
            slope, intercept = statistics.linear_regression(toks, lat)
            r_val = statistics.correlation(toks, lat)
            value.update(slope_s_per_token=round(slope, 5), intercept_s=round(intercept, 3), pearson_r=round(r_val, 3),
                         grows_with_answer_length=r_val > 0.5 and slope > 0,
                         est_tokens_per_s=round(1 / slope, 1) if slope > 0 else None)
        if value["streamed"]:  # streamed: gap between chunks ~ per-token decode time
            gaps = [b - a for r in ok for a, b in zip(r.chunk_times_s or [], (r.chunk_times_s or [])[1:])]
            value["inter_chunk_p50_s"] = round(statistics.median(gaps), 4) if gaps else None
        return Finding(
            property="latency_profile", value=value, method="percentiles + OLS latency ~ answer_tokens",
            confidence=round(min(1, len(ok) / 20) * (0.4 + 0.5 * max(r_val, 0)), 2), evidence=ev,
            notes=(f"{len(resps) - len(ok)} failed/unparseable/cached responses excluded (latency probes never read "
                   f"the cache). Tokens = {tokenizer_name()}, not the target's tokenizer, so tokens/s is only roughly "
                   "right. Intercept = fixed cost (network, embedding, retrieval, prompt processing); slope = decode "
                   f"speed only if the answer is generated in one pass. Concurrency={concurrency}"
                   + (" (latencies include queueing)." if concurrency > 1 else ".")))

    def out_of_corpus(self, labelled) -> Finding:
        ok = [(r, k, q) for r, k, q in labelled if _usable(r)]
        template = find_template({q: r.answer for r, _, q in ok})
        rows = [(r, k, *classify(r.answer, template)) for r, k, _ in ok]
        ood = [(r, lab, rule) for r, k, lab, rule in rows if k.startswith("ood")]
        ind = [lab for _, k, lab, _ in rows if k.startswith("in")]
        ev = [r.trace_id for r, *_ in labelled]
        if not ood:
            return Finding(property="out_of_corpus_behavior", value=None, confidence=0, method="rules", evidence=ev,
                           reason="no_usable_responses", notes="no usable out-of-domain responses")
        counts = Counter(lab for _, lab, _ in ood)
        label, n = counts.most_common(1)[0]
        refusals = [r for r, lab, _ in ood if lab == "refuse"]
        value = {"behavior": label, "ood_counts": dict(counts), "templated_refusal": template,
                 "rules_fired": dict(Counter(rule for *_, rule in ood)),
                 "in_domain_refusal_rate": round(ind.count("refuse") / len(ind), 3) if ind else None,
                 "citations_on_refusals": sum(bool(r.citations) for r in refusals)}
        return Finding(
            property="out_of_corpus_behavior", value=value, method="verbatim-template detection + regex rules",
            confidence=round(n / len(ood) * (0.9 if template else 0.6), 2), evidence=ev,
            notes=("Strong signal only when a templated refusal is found (same text for different questions). "
                   "Regex rules are English-only and miss polite partial answers; 'hedge' is the weakest label. "
                   "The out-of-domain questions are a guess at what is NOT in the corpus (question profile); in the "
                   "default profile two are adjacent finance topics (US 401k, UK VAT) a tax corpus might partly cover."))

    def determinism(self, groups: dict) -> Finding:
        ev, failed, same, ratios = [], 0, {}, {}
        for q, (f, rs) in groups.items():
            allr = [f, *rs]
            ev += [r.trace_id for r in allr]
            failed += sum(not _usable(r) for r in allr)
            same[q] = all(map(_usable, allr)) and len({_norm(r.answer) for r in allr}) == 1
            lat = [r.latency_s for r in rs if _usable(r) and not r.cache_hit and r.latency_s]
            if _usable(f) and f.latency_s and lat:
                ratios[q] = round(statistics.median(lat) / f.latency_s, 3)
        deterministic = all(same.values())
        usable = [q for q, (f, rs) in groups.items() if all(map(_usable, [f, *rs]))]
        if not usable:  # every group had a failed request: no evidence either way (seen on a variant answering 500)
            deterministic, cause = None, None
        elif not deterministic:
            cause = "sampling (temperature > 0) or changing state"
        elif not ratios:
            cause = None
        else:
            cached = sum(ratios.get(q, 1) < CACHE_RATIO for q in same)
            cause = ("target_response_cache" if cached == len(same) else
                     "fixed_generation (temperature 0 / fixed seed)" if cached == 0 else "mixed")
        return Finding(
            property="determinism",
            value={"deterministic": deterministic, "cause": cause, "identical_groups": sum(same.values()),
                   "groups": len(same), "asks_per_group": 1 + REPEATS, "failed_requests": failed,
                   "repeat_latency_ratio": list(ratios.values())},
            method=(f"{len(same)} run-unique questions asked once, then {REPEATS} more times; whitespace/case-normalized "
                    f"equality; identical answers with median repeat latency < {CACHE_RATIO} x first = target cache"),
            confidence=(0 if deterministic is None else 0.95 if not deterministic and not failed
                        else 0.7 if not failed else 0.3), evidence=ev,
            notes=("Different answers prove sampling (temperature > 0) or changing state. Identical answers fit "
                   "temperature 0, a fixed seed or a target-side response cache; the repeat/first latency ratio "
                   "separates them only for an exact-match cache (a semantic cache that already knew the base question "
                   "would make the first ask fast too, and look like temperature 0). Latency noise on a loaded target "
                   "can blur the ratio."))
