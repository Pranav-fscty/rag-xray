"""Hard rule: probes never see ground truth. Static check, so a path built at runtime (e.g. 'mani' + 'fest')
would slip past it; it catches mistakes, not a determined cheat."""
import ast
from pathlib import Path

PROBES = Path(__file__).resolve().parent.parent / "xray" / "probes"


def _violations(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.startswith("xray.scoring")]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # relative: "from ..scoring import x" (level 2 from xray/probes) or "from .. import scoring"
            if mod.startswith("xray.scoring") or (node.level >= 2 and mod.startswith("scoring")) \
                    or (node.level >= 2 and not mod and any(a.name == "scoring" for a in node.names)) \
                    or (mod == "xray" and any(a.name == "scoring" for a in node.names)):
                out.append(f"from {'.' * node.level}{mod} import ...")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "manifest" in node.value.lower():
            out.append(f"string mentions manifest: {node.value[:60]!r}")
    return out


def test_probes_never_touch_scoring_or_manifest():
    files = list(PROBES.rglob("*.py"))
    assert files
    bad = {str(f.relative_to(PROBES)): v for f in files if (v := _violations(f))}
    assert not bad, bad


def test_checker_catches_violations(tmp_path):
    for src in ("from xray.scoring import x", "import xray.scoring.m", "from ..scoring import x",
                "from .. import scoring", "from xray import scoring", "open('ground_truth/pipeline_manifest.json')"):
        p = tmp_path / "bad.py"
        p.write_text(src)
        assert _violations(p), src


# --- Runtime guard: an audit hook records every file a probe opens or lists while it runs. ---
import asyncio  # noqa: E402
import contextlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import httpx  # noqa: E402

REPO = PROBES.parent.parent
# inside the repo but still off-limits to probes: ground truth and scored results
FORBIDDEN = [REPO / "ground_truth", REPO / "docs" / "results", REPO / "xray" / "scoring"]
_seen: list[str] | None = None  # None = guard off
_last: list[str] = []           # everything the last guarded block touched, inside the repo or not


def _hook(event, args):
    if _seen is not None and event in ("open", "os.listdir", "os.scandir", "glob.glob") and args:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            _seen.append(os.fsdecode(path))


sys.addaudithook(_hook)  # cannot be removed; inert while _seen is None


@contextlib.contextmanager
def outside_repo_access(allow=()):
    """Yields a list that, after the block, holds every path opened/listed in it that is outside the repo and outside
    the `allow` dirs (a target's corpus_dir and question profile: operator-provided inputs probes may read)."""
    global _seen
    _seen, out = [], []
    try:
        yield out
    finally:
        seen, _seen = _seen, None
        _last[:] = seen
        ok = [REPO, *(Path(a).resolve() for a in allow)]
        out += [p for p in seen if not any(Path(p).resolve().is_relative_to(d) for d in ok)
                or any(Path(p).resolve().is_relative_to(f) for f in FORBIDDEN)]


def _run(probe_cls, settings):
    from mock_target import app as mock
    from xray.client import XrayClient

    async def go():
        async with XrayClient(settings, transport=httpx.ASGITransport(app=mock.app)) as c:
            return await probe_cls().run(c)
    return asyncio.run(go())


def test_probes_open_no_file_outside_repo(settings, monkeypatch):
    import tiktoken.registry

    from mock_target import app as mock
    from xray import tokens
    from xray.config import AdapterConfig
    from xray.probes.base import discover
    monkeypatch.setattr(mock, "SIM", mock.Sim())  # simulated pipeline: fast for long questions (the legacy mock isn't)
    s = settings(adapter=AdapterConfig(answer_path="answer", citations_path="citations"))
    probes = {n: c for n, c in discover().items() if not n.startswith("_")}
    assert {"baseline", "llm", "context", "retrieval", "chaos"} <= set(probes)
    saw_tokenizer = []
    for name, cls in probes.items():
        _run(cls, s)                       # warm-up: lazy imports of stdlib/site-packages happen here
        tokens._encoder.cache_clear()      # force the tokenizer file to be opened again under the guard
        tiktoken.registry.ENCODINGS.clear()
        with outside_repo_access() as bad:
            _run(cls, s)
        assert not bad, f"probe {name} touched files outside the repo: {bad}"
        saw_tokenizer.append(any(tokens.ENC_FILE in p for p in _last))
    assert any(saw_tokenizer), "guard saw nothing: hook not observing the probe runs"


def test_chaos_with_faults_opens_no_file_outside_repo(settings, tmp_path, monkeypatch):
    """The chaos probe with faults on (fake docker, simulated mock), guarded like the other probes."""
    from mock_target import app as mock
    from tests.test_phase_b import PROFILE, FakeDocker
    from xray.config import AdapterConfig, FaultsConfig
    from xray.probes.chaos import Chaos
    prof = REPO / "tests" / "_guard_profile.toml"  # inside the repo: a tmp_path profile would trip the guard
    prof.write_text(PROFILE, encoding="utf-8")
    monkeypatch.setattr(mock, "SIM", mock.Sim())
    monkeypatch.setattr(mock, "STATE", {"paused": set(), "stopped": set(), "cold": False})
    monkeypatch.setattr(Chaos, "runner", staticmethod(FakeDocker()))
    s = settings(question_profile=str(prof), adapter=AdapterConfig(answer_path="answer", citations_path="citations"),
                 faults=FaultsConfig(enabled=True, container_prefix="proj-", pause_s=0.2, health_timeout_s=5))
    try:
        _run(Chaos, s)
        with outside_repo_access() as bad:
            _run(Chaos, s)
        assert not bad and _last, bad
    finally:
        prof.unlink()


def test_runtime_guard_catches_outside_access(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("x")
    with outside_repo_access() as bad:
        f.read_text()
        os.listdir(tmp_path)
        open(REPO / "README.md").close()
    assert str(f) in bad and str(tmp_path) in bad and len(bad) == 2


def test_context_reads_only_the_corpus_dir_outside_the_repo(settings, tmp_path, monkeypatch):
    """Probe v4 (DECISIONS 55): the context probe opens the operator's corpus_dir, and nothing else outside the repo."""
    import uuid

    import xray.probes.corpus as corpus_mod
    from mock_target import app as mock
    from tests.test_phase_b import PROFILE
    from xray.config import AdapterConfig
    from xray.probes.context import Context
    prof = REPO / "tests" / f"_guard_profile_{uuid.uuid4().hex[:6]}.toml"
    prof.write_text(PROFILE, encoding="utf-8")
    monkeypatch.setattr(mock, "SIM", mock.Sim(top_k=5, sections=True))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, text in mock.corpus_files(mock.SIM).items():
        (corpus / name).write_text(text, encoding="utf-8")
    s = settings(question_profile=str(prof), corpus_dir=corpus, concurrency=1,
                 adapter=AdapterConfig(answer_path="answer", citations_path="citations"))
    try:
        _run(Context, s)  # warm-up
        corpus_mod._files.cache_clear()
        corpus_mod._lines.cache_clear()
        with outside_repo_access(allow=[corpus]) as bad:
            out = _run(Context, s)
        assert not bad, bad
        assert any(Path(p).resolve().is_relative_to(corpus.resolve()) for p in _last), "corpus never read under the guard"
        assert next(f for f in out if f.property == "chunk_size").value == 128
        corpus_mod._files.cache_clear()
        corpus_mod._lines.cache_clear()
        with outside_repo_access() as bad:  # without the allowance the same reads are flagged
            _run(Context, s)
        assert bad
    finally:
        prof.unlink()
