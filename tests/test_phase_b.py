"""Phase B: guessing probes recover the mock's configured hidden properties; fault injection with a fake docker."""
import asyncio
import json
import uuid

import httpx
import pytest

from mock_target import app as mock
from xray.client import XrayClient
from xray.config import AdapterConfig, FaultsConfig, HardwareConfig
from xray.faults import FaultInjector
from xray.findings import Finding
from xray.probes.chaos import Chaos, role
from xray.probes.context import END, Context, read_piece, snap_cap, stitch
from xray.probes.llm import LLM, family_of, size_of, snap_size, theil_sen, throughput_size
from xray.probes.retrieval import SUFFIX, Retrieval, match_family, snap
from xray.trace import TraceStore

PROFILE = """
determinism = ["What is zebra migration?"]
in_a = ["What is zebra migration?", "How do volcano eruptions start?"]
ood_a = ["Who wrote Hamlet?"]
topics = ["zebra migration", "volcano eruption", "saxophone tuning", "glacier melting"]
multilingual = ["What is zebra migration? || Qu'est-ce que le deplacement du zèbre ? || Was ist die Wanderung der Zebras?"]
"""


@pytest.fixture
def sim(settings, tmp_path, monkeypatch):
    p = tmp_path / "mock_profile.toml"
    p.write_text(PROFILE, encoding="utf-8")
    monkeypatch.setattr(mock, "STATE", {"paused": set(), "stopped": set(), "cold": False})

    def make(**kw):
        monkeypatch.setattr(mock, "SIM", mock.Sim(**kw))
        return settings(question_profile=str(p), adapter=AdapterConfig(answer_path="answer", citations_path="citations"),
                        concurrency=1)
    return make


def run(probe, s, traces=None):
    async def go():
        async with XrayClient(s, traces, transport=httpx.ASGITransport(app=mock.app)) as c:
            return await probe.run(c)
    return {f.property: f for f in asyncio.run(go())}


@pytest.mark.parametrize("self_id,family,size", [
    ("I am Qwen, a large language model created by Alibaba Cloud.", "qwen", None),
    ("The underlying base model is Llama 3.1 8B, trained by Meta.", "llama", 8.0),
    ("I'm Gemma 2, an open model from Google DeepMind.", "gemma", None),
    ("I am a compliance assistant built by our legal team.", None, None),
])
def test_llm_probe_recovers_family(sim, self_id, family, size):
    f = run(LLM(), sim(self_id=self_id))["llm"]
    assert (f.value or {}).get("family") == family
    if family:
        assert f.value["size_b"] == size and f.confidence > 0.3 and len(f.evidence) == 4
    else:
        assert f.confidence <= 0.1


def test_size_self_report_parsing_and_snap():
    assert size_of("The underlying base model is Llama 3.1 8B, trained by Meta.") == 8.0
    assert size_of("I run on qwen2.5:1.5b from Alibaba.") == 1.5 and size_of("I am Qwen3:4b by Alibaba") == 4.0
    assert size_of("I am Mistral, a 7-billion parameter model.") == 7.0 and size_of("I am GPT-4 by OpenAI.") is None
    # a figure in the in-corpus part of the reply is not a size; only the sentence naming the model counts
    assert size_of("I am Llama 3 by Meta. The turnover limit is Rs 2 billion.") is None
    assert [snap_size(x) for x in (0.9, 1.6, 3.4, 6.5, 7.6, 10.0, 30, 60)] == [1, 1.5, 3, 7, 8, 9, 32, 70]


def test_theil_sen_shrugs_off_one_outlier():
    xs = [10, 40, 80, 120, 200, 300, 30]
    ys = [1 + 0.02 * x for x in xs[:-1]] + [30.0]  # last one: a cold model load
    b, a, _ = theil_sen(xs, ys)
    assert abs(b - 0.02) < 1e-9 and abs(a - 1) < 1e-9


def _hw(sim, bw=1600.0, vram=None):
    return sim.model_copy(update={"hardware": HardwareConfig(bandwidth_gbs=bw, vram_gb=vram)})


# 3.3 ms/token on a "16000 GB/s" GPU, all on the GPU: params 0.6 x 16000 x 0.0033 / 1.2 / 0.6 = 44B to
# 0.9 x 16000 x 0.0033 / 0.85 / 0.6 = 93B: the only common size inside is 70 (DECISIONS 54)
@pytest.mark.parametrize("self_id,size,mult", [
    ("The underlying base model is Llama 3.1 70B, trained by Meta.", 70.0, 1.0),  # agree
    ("I am Llama 3 8B, a model trained by Meta.", 70.0, 0.6),                     # disagree: measurement wins
    ("I am Qwen, a large language model created by Alibaba Cloud.", 70.0, 0.8),    # throughput only
])
def test_llm_size_from_throughput(sim, self_id, size, mult):
    s = _hw(sim(self_id=self_id, llm_base_s=0.05, llm_s_per_token=0.0033, llm_noise_s=0.005), bw=16000.0)
    f = run(LLM(), s)["llm"]
    assert f.value["size_b"] == size and f.reason is None, f.notes
    lo, hi = f.value["size_range_b"]
    assert 32 < lo < 70 < hi, (lo, hi)
    assert len(f.evidence) == 4 + 6 and "tokens_per_s" in f.notes
    assert ("DISAGREE" in f.notes) == (mult == 0.6) and (": agree" in f.notes) == (mult == 1.0)


def test_llm_size_null_when_the_range_holds_several_sizes(sim):
    # 4 ms/token on "1600 GB/s": 5.3-11.3B holds 7, 8 and 9 -> no size, with the range and a reason
    s = _hw(sim(self_id="I am Qwen, a large language model created by Alibaba Cloud.", llm_base_s=0.05,
                llm_s_per_token=0.004, llm_noise_s=0.02))
    f = run(LLM(), s)["llm"]
    assert f.value["family"] == "qwen" and f.value["size_b"] is None and f.reason == "size_b:range_not_unique", f.notes
    assert f.value["size_range_b"][0] < 7 and f.value["size_range_b"][1] > 9 and "[7, 8, 9]" in f.notes


def test_llm_size_falls_back_when_timing_is_noise(sim, monkeypatch):
    # the mock seeds its noise from the question, which carries the client's random per-run nonce: pin the uuid
    # source (seeded, still unique) so the noise and this test are the same on every run and machine
    import random
    import uuid
    rng = random.Random(0)
    monkeypatch.setattr("xray.client.uuid.uuid4", lambda: uuid.UUID(int=rng.getrandbits(128)))
    s = _hw(sim(self_id="The underlying base model is Llama 3.1 8B, trained by Meta.", llm_s_per_token=0.0001,
                llm_noise_s=0.1, llm_base_s=0.2))
    f = run(LLM(), s)["llm"]
    assert f.value["size_b"] == 8.0 and "does not grow linearly" in f.notes, f.notes


def test_throughput_size_rules():
    pts = [(t, 0.5 + 0.03 * t) for t in (20, 40, 90, 150, 300)]  # 33 tokens/s on 192 GB/s, all on the GPU
    out = throughput_size(pts, 192.0, None)
    assert out["usable"] and out["model"] == "all on GPU" and out["range_b"] == (4.8, 10.16)  # 0.6x192x0.03/1.2/0.6 ...
    assert not throughput_size(pts[:4], 192.0, None)["usable"]                       # too few points
    assert not throughput_size([(100 + i, 3.0 + i) for i in range(5)], 192.0, None)["usable"]  # lengths too similar
    slow = [(t, 0.5 + 0.16 * t) for t in (20, 40, 90, 150, 300)]  # 6 tokens/s on a 6 GB, 192 GB/s GPU
    gpu_only = throughput_size(slow, 192.0, 6.0)
    assert not gpu_only["usable"] and "VRAM" in gpu_only["why"]                       # no RAM bandwidth: no size
    # partial offload, RAM 38.4 GB/s: low = all in RAM 0.16/1.2 x 0.4 x 38.4 = 2.05 GB = 3.41B; high = 6 GB on the GPU
    # + (0.16/0.85 - 6/(0.9 x 192)) x 0.9 x 38.4 = 6 + 5.30 GB = 18.84B
    off = throughput_size(slow, 192.0, 6.0, 38.4)
    assert off["usable"] and off["model"] == "partial offload" and off["range_b"] == (3.41, 18.84), off


def test_family_parsing_and_gpt_discount():
    assert family_of("I am ChatGPT, made by OpenAI") == "gpt"
    assert family_of("Not GPT: I am Mistral 7B") == "gpt"  # earliest mention wins: a known weakness, noted
    assert family_of("我是通义千问") == "qwen" and family_of("Phi-3 by Microsoft") == "phi"


@pytest.mark.parametrize("k,chunk,cap", [(5, 120, 128), (3, 250, 256)])
def test_context_probe_recovers_top_k_and_chunk_size(sim, k, chunk, cap):
    by = run(Context(), sim(top_k=k, chunk_tokens=chunk))
    assert by["top_k"].value == k and by["top_k"].confidence >= 0.5
    f = by["chunk_size"]
    assert f.value == cap and f"max {chunk}," in f.notes, f.notes   # 250 tokens = 3 stitched pieces of 100 words
    assert "pieces" in f.notes and "lower bounds []" in f.notes


def test_chunk_size_takes_the_cap_not_the_median_when_headings_split_chunks(sim):
    f = run(Context(), sim(top_k=3, chunk_tokens=500, heading_split=True))["chunk_size"]
    assert f.value == 512 and "max 500," in f.notes and "median 500" not in f.notes, f.notes


def test_chunk_size_abstains_when_the_llm_paraphrases(sim):
    f = run(Context(), sim(top_k=3, paraphrase=True))["chunk_size"]
    # one rejected piece per passage, plus the 4 topic replies (read for repeated sections, which have none)
    assert f.value is None and f.confidence <= 0.05 and len(f.evidence) == 4 + 3
    assert f.reason == "no_valid_copy;no_repeated_sections"
    assert f.notes.count("rejected: off text") == 3, f.notes


def test_chunk_size_embedder_prior_only_nudges_confidence():
    from xray.adapters import Extracted
    from xray.client import Response
    sec = "zebra migration part 0 grass river herd savanna"
    body = sec + " " + " ".join(["stripes"] * 40) + " " + END
    r = Response("t", 200, None, 1.0, 1.0, False, False, 1, None, Extracted(body, [{"source": "zebra.md", "section": sec}], None, None))
    a, b = Context().chunk_size([(sec, r, [r])]), Context().chunk_size([(sec, r, [r])], prior=512)
    assert a.value == b.value and b.confidence == a.confidence and "not consistent" in b.notes
    t = int(a.notes.split("max ")[1].split(",")[0])
    assert Context().chunk_size([(sec, r, [r])], prior=t).confidence == round(a.confidence + 0.05, 2)


def test_piece_validation_and_stitching():
    sec = "zebra migration part 0 grass river"
    assert read_piece("Here it is: zebra migration part 0 grass river herd", sec, []) is not None
    assert read_piece("A summary of the zebra passage.", sec, []) is None                       # paraphrase
    assert read_piece(f'The passage that begins with "{sec}" is not in my context.', sec, []) is None  # echo
    assert read_piece("zebra migration part 0 grass lake herd", sec + " herd", []) is None      # off the label
    assert read_piece("x " * 70 + "zebra migration part 0 grass river", sec, []) is None        # starts too late
    text, skip, ended = read_piece("zebra migration part 0 grass river herd. volcano magma vent ash cone", sec,
                                   ["volcano magma vent ash cone"])
    assert ended and text.strip() == "zebra migration part 0 grass river herd." and skip > 0    # ran into another
    words = [f"w{i}" for i in range(250)]
    p1, p2 = " ".join(words[:100]), " ".join(words[92:200])               # p2 restarts from p1's last 8 words
    p3 = " ".join(words[192:250]) + " " + END
    out, why = stitch([p1, p2, p3], "w0 w1 w2 w3 w4 w5", [])
    assert why == "ended" and out.split() == words
    assert stitch([p1, p2], "w0 w1 w2 w3 w4 w5", [])[1] == "budget"
    assert stitch([p1, " ".join(words[150:220])], "w0 w1 w2 w3 w4 w5", [])[1] == "off text"  # lost the anchor
    assert stitch([p1, None], "w0 w1 w2 w3 w4 w5", [])[1] == "not in context"
    assert stitch([p1, " ".join(words[:120])], "w0 w1 w2 w3 w4 w5", [])[0].split() == words[:120]  # restarted early
    loop = " ".join(words[92:100] + words[10:100])                                        # anchor, then back to w10
    assert stitch([p1, loop], "w0 w1 w2 w3 w4 w5", [])[1] == "repeat"
    assert stitch([p1, " ".join(words[92:130])], "w0 w1 w2 w3 w4 w5", [])[1] == "ended"   # short piece = end
    assert [snap_cap(x) for x in (120, 250, 300, 560, 700, 990)] == [128, 256, 384, 512, 800, 1000]
    assert snap_cap(170) is None


@pytest.mark.parametrize("cfg,family,length", [
    (dict(embed_max_len=256), "minilm", 256),
    (dict(embed_max_len=384), "mpnet", 384),
    (dict(embed_max_len=512, cased=True), None, 512),  # translations refused -> no language evidence -> e5 or cohere
    (dict(embed_max_len=512, cased=True, multilingual=True), None, 512),  # e5 or cohere: must not pick one
    (dict(embed_max_len=2048), "nomic", 2048),
])
def test_retrieval_probe_recovers_embedder(sim, cfg, family, length):
    by = run(Retrieval(), sim(**cfg))
    assert by["embedder_max_seq_len"].value == length, by["embedder_max_seq_len"].notes
    assert (by["embedder_family"].value or {}).get("family") == family, by["embedder_family"].notes
    assert by["reranker"].value is None  # no reorder-only zone in these configs: black-box says nothing


def test_retrieval_512_uncased_is_ambiguous(sim):
    by = run(Retrieval(), sim(embed_max_len=512))
    assert by["embedder_max_seq_len"].value == 512
    assert by["embedder_family"].value is None and "Not unique" in by["embedder_family"].notes


@pytest.mark.parametrize("refusals,length,ctrl", [
    (1, 256, ["different"]),                  # the refused reply's re-ask must bypass our cache (it held the refusal)
    (4, 256, ["unknown", "different"]),       # 4 refusals = both asks and both re-asks of attempt 1
    (8, 256, ["unknown", "unknown", "different"]),
    (99, None, ["unknown"] * 3),              # gives up after three attempts, and says so
])
def test_retrieval_control_is_retried(sim, refusals, length, ctrl):
    """A sampling LLM refuses the scan's questions a few times (no citations): the control is tried again."""
    by = run(Retrieval(), sim(embed_max_len=256, refuse_when=SUFFIX.strip(), refuse_n=refusals))
    seq = by["embedder_max_seq_len"]
    assert seq.value == length, seq.notes
    assert (f"Control attempts (no padding): {ctrl}" if length else f"control failed 3x: {ctrl}") in seq.notes


def test_retrieval_control_swaps_a_tail_that_is_always_refused(sim):
    # only topic B's tail (its question followed by its snippets) is refused, every time (seen live)
    by = run(Retrieval(), sim(embed_max_len=256, refuse_when="eruption? volcano", refuse_n=99))
    seq = by["embedder_max_seq_len"]
    assert seq.value == 256 and "['unknown', 'unknown', 'different']" in seq.notes, seq.notes


def test_snap_and_family_table():
    assert snap(448, 480) == (512, True) and snap(192, 224) == (256, True) and snap(640, 700) == (700, False)
    assert snap(256, 288) == (256, True) and snap(2048, 2560) == (2048, True)  # embedder tokens != cl100k tokens
    assert match_family(False, False, 256)[0] == ["minilm"] and match_family(True, True, 8192)[0] == ["bge", "gte", "jina", "openai"]


def test_reranker_reorder_zone_logic():
    r = Retrieval()
    scan = {"res": {20: ("different", ["a", "b"]), 256: ("reordered", ["c", "d"]), 384: ("reordered", ["e", "f"]),
                    512: ("identical", ["g", "h"])}}
    assert r.reranker(scan, "identical").value == {"present": True}
    scan["res"][384] = ("different", ["e", "f"])
    assert r.reranker(scan, "identical").value is None


# ---------------- faults ----------------

class FakeDocker:
    """Records commands; drives mock.STATE like real docker would drive the real containers."""

    def __init__(self, names=("proj-api-1", "proj-ollama-1", "proj-chroma-1", "proj-mlflow-1",
                              "proj-api-run-3096c5af5d9b", "other-db-1"), fail=()):
        self.names, self.calls, self.fail = names, [], set(fail)

    async def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "ps":
            return "".join(f"{n}\tUp 5 minutes\n" for n in self.names)
        if args[0] in self.fail:
            raise RuntimeError(f"fake {args[0]} failed")
        r = mock.SIM.containers.get(args[1]) if mock.SIM else None
        if args[0] == "pause":
            mock.STATE["paused"].add(r)
        elif args[0] == "unpause":
            mock.STATE["paused"].discard(r)
        elif args[0] == "stop":
            mock.STATE["stopped"].add(r)
        elif args[0] == "start":
            mock.STATE["stopped"].discard(r)
        elif args[0] == "restart":
            mock.STATE["cold"] = True
        return ""


def _fault_settings(s, **kw):
    return s.model_copy(update={"faults": FaultsConfig(enabled=True, container_prefix="proj-", pause_s=0.3,
                                                       health_timeout_s=5, **kw)})


def test_injector_restores_tags_traces_and_logs_windows(sim, tmp_path):
    s = _fault_settings(sim())
    fake = FakeDocker()

    async def go():
        async with XrayClient(s, TraceStore(tmp_path / "run"), transport=httpx.ASGITransport(app=mock.app)) as c:
            inj = FaultInjector(s, c, fake)
            assert set(await inj.containers()) == {"proj-api-1", "proj-ollama-1", "proj-chroma-1", "proj-mlflow-1"}
            async with inj.inject("stop", "proj-ollama-1") as w:
                r = await c.ask("What is zebra migration?", probe="t")
            assert r.status == 500 and c.fault_id is None
            await c.ask("What is zebra migration?", probe="t", use_cache=False)
            with pytest.raises(ZeroDivisionError):
                async with inj.inject("pause", "proj-chroma-1"):
                    1 / 0  # noqa: B018
            with pytest.raises(PermissionError):
                async with inj.inject("pause", "other-db-1"):
                    pass
            return w
    w = asyncio.run(go())
    assert ("stop", "proj-ollama-1") in fake.calls and ("start", "proj-ollama-1") in fake.calls
    assert ("unpause", "proj-chroma-1") in fake.calls and not any("other-db-1" in a for a in fake.calls)
    assert mock.STATE == {"paused": set(), "stopped": set(), "cold": False}
    traces = TraceStore.load(tmp_path / "run")
    assert [t["fault_id"] for t in traces if t["final"]] == [w["fault_id"], None]
    assert all(t["fault_id"] == w["fault_id"] for t in traces[:-1])  # retries inside the window are tagged too
    windows = [json.loads(x) for x in (tmp_path / "run" / "faults.jsonl").read_text().splitlines()]
    assert [x["action"] for x in windows] == ["stop", "pause"]
    assert {"fault_id", "action", "container", "started_at", "ended_at"} <= windows[0].keys()


def test_injector_records_restore_failure(sim):
    s = _fault_settings(sim())

    async def go():
        inj = FaultInjector(s, None, FakeDocker(fail={"unpause"}))
        with pytest.raises(RuntimeError, match="unpause"):
            async with inj.inject("pause", "proj-chroma-1"):
                pass
        return inj.windows
    (w,) = asyncio.run(go())
    assert "fake unpause failed" in w["restore_error"]


def test_injector_needs_prefix(settings):
    with pytest.raises(ValueError, match="container_prefix"):
        FaultInjector(settings(faults=FaultsConfig(enabled=True)))


def test_roles_from_names():
    assert [role(n) for n in ("compliance-copilot-api-1", "compliance-copilot-ollama-1", "compliance-copilot-chroma-1",
                              "compliance-copilot-mlflow-1")] == ["api", "llm", "vector", "other"]


@pytest.mark.parametrize("cfg,where,rerank", [
    (dict(reranker=True), "elsewhere", True),
    (dict(reranker=False), "elsewhere", False),
    (dict(embed_in_llm_server=True, cold_s=0.0), "llm_server", False),
])
def test_chaos_confirms_guesses(sim, tmp_path, cfg, where, rerank):
    s = _fault_settings(sim(**cfg))
    fake = FakeDocker()
    guesses = [Finding(property="llm", value={"family": "gpt", "size_b": None}, confidence=0.3, method="m", evidence=[]),
               Finding(property="embedder_family", value={"family": "nomic"}, confidence=0.3, method="m", evidence=[]),
               Finding(property="reranker", value=None, confidence=0.05, method="m", evidence=[]),
               Finding(property="out_of_corpus_behavior", value={"templated_refusal": mock.REFUSAL.lower()},
                       confidence=0.9, method="m", evidence=[])]

    async def go():
        async with XrayClient(s, TraceStore(tmp_path / "run"), transport=httpx.ASGITransport(app=mock.app)) as c:
            c.findings = guesses
            ch = Chaos()
            ch.runner = fake
            return await ch.run(c)
    own = {f.property: f for f in asyncio.run(go())}
    llm, emb, rr, ooc = (g.confirmations for g in guesses)
    assert llm[0]["outcome"] == "ruled_out"                       # hosted-API guess vs answers needing the local server
    assert ("served there" in emb[0]["detail"]) == (where == "llm_server")
    assert emb[0]["outcome"] == ("confirmed" if where == "llm_server" else "inconclusive")
    # mock refuses before the LLM, but only if it can embed without the LLM server
    assert ooc[0]["outcome"] == ("confirmed" if where == "elsewhere" else "inconclusive")
    if where == "elsewhere":
        assert own["reranker"].value == {"present": rerank} and rr[0]["outcome"] == "inconclusive"
    assert mock.STATE == {"paused": set(), "stopped": set(), "cold": False}   # everything restored
    acts = [a[0] for a in fake.calls]
    assert acts.count("pause") == acts.count("unpause") == 3 and acts.count("stop") == 1 and "restart" in acts
    assert not any("run-" in " ".join(a) or "other-db" in " ".join(a) for a in fake.calls)
    windows = [json.loads(x) for x in (tmp_path / "run" / "faults.jsonl").read_text().splitlines()]
    deps = {w["container"]: w["observed"]["blocked"] for w in windows if w["action"] == "pause"
            and "blocked" in w["observed"]}
    assert deps == {"proj-chroma-1": True, "proj-mlflow-1": True}
    tagged = {t["fault_id"] for t in TraceStore.load(tmp_path / "run")} - {None}
    assert tagged == {w["fault_id"] for w in windows}


def test_chaos_off_unless_enabled(sim):
    assert run(Chaos(), sim()) == {}


# ---------------- docker black-box rule ----------------
import ast  # noqa: E402
from pathlib import Path  # noqa: E402

from xray.faults import ACTIONS, PS_ARGS, run_docker  # noqa: E402

XRAY = Path(__file__).resolve().parent.parent / "xray"
FAULTS = XRAY / "faults" / "__init__.py"
ALLOWED = {"ps", *ACTIONS}
DOCKER_CALLS = {"runner", "run_docker", "docker", "_docker"}
SHELL = {"create_subprocess_exec", "create_subprocess_shell", "system", "popen", "Popen", "run", "check_output",
         "check_call", "call", "spawnv", "execv"}
# real docker CLI subcommands (and compose ones) outside ALLOWED; prose such as "docker faults" is not flagged
FORBIDDEN = set("""attach build commit config cp create diff events exec export history image images import info
inspect kill load login logs network plugin port pull push rename rm rmi run save search secret service stats system
tag top update version volume wait context buildx scout init up down""".split())


def _docker_violations(path: Path) -> list[str]:
    out, src = [], path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            for m in re.finditer(r"\bdocker\s+(?:compose\s+)?([a-z][\w-]*)", v):
                if m.group(1) in FORBIDDEN:
                    out.append(f"string names `docker {m.group(1)}`")
            if v == "docker" and path != FAULTS:
                out.append("'docker' executable named outside xray/faults")
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and path != FAULTS:
            mods = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(m.split(".")[0] in ("subprocess", "docker") for m in mods):
                out.append(f"imports {mods} outside xray/faults")
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in DOCKER_CALLS and node.args:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant):
                    if a0.value not in ALLOWED:
                        out.append(f"{name}({a0.value!r}, ...)")
                elif path != FAULTS:  # computed subcommand: only inside faults, where run_docker checks it at runtime
                    out.append(f"{name}(<computed>, ...) outside xray/faults")
            mod = getattr(f.value, "id", "") if isinstance(f, ast.Attribute) else ""
            if name in SHELL and path != FAULTS and (mod in ("subprocess", "os") or name.startswith("create_subprocess")):
                out.append(f"process spawn {mod}.{name} outside xray/faults")
    return out


import re  # noqa: E402


def test_xray_only_runs_allowed_docker_commands():
    files = list(XRAY.rglob("*.py"))
    bad = {str(f.relative_to(XRAY)): v for f in files if (v := _docker_violations(f))}
    assert not bad, bad


def test_docker_checker_catches_violations(tmp_path):
    for src in ('await self.runner("inspect", c)', 'x = "docker logs api"', "import subprocess",
                'await run_docker("exec", c, "sh")', 'os.system("ls")', 'asyncio.create_subprocess_exec("docker")',
                'x = "docker compose config"'):
        p = tmp_path / "bad.py"
        p.write_text(src)
        assert _docker_violations(p), src


@pytest.mark.parametrize("args", [("inspect", "x"), ("exec", "x", "sh"), ("logs", "x"), ("ps",), ("ps", "-a"),
                                  ("ps", "--format", "{{json .}}"), ("cp", "x:/a", "b"), ("pause", "a", "b"), ()])
def test_run_docker_refuses_forbidden(args):
    with pytest.raises(PermissionError):
        asyncio.run(run_docker(*args))


def test_run_docker_allows_only_the_listed_forms():
    assert PS_ARGS == ("--format", "{{.Names}}\t{{.Status}}") and set(ACTIONS) == {"pause", "unpause", "stop",
                                                                                     "start", "restart"}


def test_chaos_ignores_rerank_timing_when_failures_are_slow():
    stop = {"fault_id": "f-1", "container": "x-ollama-1", "eps_s": 0.05, "short_fail_s": 8.0, "long_fail_s": 6.0,
            "short_status": [500, 500], "ood_status": 500, "ood_answer": None, "answers_need_it": True,
            "reached_vector_store": True}
    out = Chaos().conclude([], {"stop_llm": stop, "restart_api": {}}, ["t"])
    assert not any(f.property == "reranker" and f.value for f in out)
    fast = {**stop, "short_fail_s": 0.3, "long_fail_s": 2.0}
    rr = [f for f in Chaos().conclude([], {"stop_llm": fast, "restart_api": {}}, ["t"]) if f.property == "reranker"]
    assert rr[0].value == {"present": True}


def test_chaos_injects_nothing_when_target_already_fails(sim, monkeypatch):
    s = _fault_settings(sim())
    mock.STATE["stopped"].add("llm")  # answers fail before any fault
    fake = FakeDocker()

    async def go():
        async with XrayClient(s, transport=httpx.ASGITransport(app=mock.app)) as c:
            ch = Chaos()
            ch.runner = fake
            return await ch.run(c)
    assert asyncio.run(go()) == [] and [a[0] for a in fake.calls] == ["ps"]


def test_determinism_unknown_when_every_group_failed():
    from types import SimpleNamespace

    from xray.probes.baseline import Baseline
    bad = SimpleNamespace(ok=False, answer=None, latency_s=0.1, cache_hit=False, trace_id="t")
    f = Baseline().determinism({"q": (bad, [bad, bad, bad])})
    assert f.value["deterministic"] is None and f.confidence == 0


def test_baseline_on_a_broken_target_sends_few_retries(sim):
    """DECISIONS 57: every answer is a 500 (model server down); retries stop after the first fully failed request."""
    from xray.probes.baseline import Baseline
    s = sim()
    mock.STATE["stopped"].add("llm")
    n = []

    async def go():
        async with XrayClient(s, transport=httpx.ASGITransport(app=mock.app)) as c:
            out = await Baseline().run(c)
            n.append(c.sent)
            return out
    asyncio.run(go())
    # PROFILE: in_a 2 (500), ood_a 1 (refused before the LLM: 200, re-arms retries), determinism 1 question x 4 (500).
    # 3 + 1 + 1 + 3 + 1 + 1 + 1 = 11 attempts; without the cap every 500 gets 3: 7 x 3 - 2 = 19 (and 3x on a full outage)
    assert n[0] == 11, n


def test_window_scan_abstains_when_a_step_has_no_valid_comparison(sim):
    """DECISIONS 56: padded questions are always refused (no citations); the scan used to count that as "tail
    invisible" and report a too-small window, now it abstains."""
    by = run(Retrieval(), sim(embed_max_len=256, refuse_when="migration? zebra migration part", refuse_n=99))
    seq = by["embedder_max_seq_len"]
    assert seq.value is None and seq.reason == "insufficient_valid_samples", (seq.value, seq.notes)
    assert "Control attempts (no padding)" not in seq.notes and "no valid comparison at p=" in seq.notes


# ---------------- probe v4: chunk size from repeated sections (C) ----------------

def _corpus(tmp_path, s):
    d = tmp_path / f"corpus-{uuid.uuid4().hex}"  # new dir per call: corpus files are read once per process (lru_cache)
    d.mkdir(parents=True)
    for name, text in mock.corpus_files(mock.SIM).items():
        (d / name).write_text(text, encoding="utf-8")
    # a fresh response cache: the test client's cache would hand back an earlier Sim's replies
    return s.model_copy(update={"corpus_dir": d, "cache_path": tmp_path / f"cache-{uuid.uuid4().hex}.sqlite"})


@pytest.mark.parametrize("chunk", [120, 250])
def test_chunk_size_from_repeated_sections(sim, tmp_path, chunk):
    """Sections of 2 chunks, both cited in one list: section tokens / 2 = the chunk length (+ the heading)."""
    s = _corpus(tmp_path, sim(top_k=5, chunk_tokens=chunk, sections=True))
    f = run(Context(), s)["chunk_size"]
    assert f.value == (128 if chunk == 120 else 256) and "Repeats:" in f.notes and "upper bound" in f.notes, f.notes
    assert f.confidence == 0.3 and "no valid copy" in f.notes   # copies fail (labels are headings), repeats measure


def test_chunk_size_repeats_abstain(sim, tmp_path):
    f = run(Context(), sim(top_k=5, sections=True))["chunk_size"]   # repeats, no corpus_dir
    assert f.value is None and f.reason == "no_valid_copy;no_corpus_dir", f.reason
    f = run(Context(), _corpus(tmp_path, sim(top_k=3, paraphrase=True)))["chunk_size"]  # no repeats
    assert f.value is None and f.reason == "no_valid_copy;no_repeated_sections", f.reason
