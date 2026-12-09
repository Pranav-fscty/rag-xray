"""Settings: defaults < xray.toml < XRAY_* env vars (nested with __, e.g. XRAY_ADAPTER__ANSWER_PATH=data.text)."""
from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict, TomlConfigSettingsSource


class AdapterConfig(BaseModel):
    """Everything target-specific. Fix field names here (or in xray.toml), never in code."""
    ask_method: str = "POST"
    ask_path: str = "/ask"
    question_field: str = "question"          # dotted path inside the request body
    extra_body: dict = {}                     # merged into every request body
    answer_path: str | None = None            # dotted path in the JSON reply; None = auto-detect common keys
    citations_path: str | None = None         # same; None = auto-detect
    stream_text_path: str | None = None       # streamed replies: dotted path of the text piece in each event
    health_path: str | None = "/health"
    citation_id_fields: list[str] | None = None  # keep only these keys of a dict citation (None = all keys)


class ServerConfig(BaseModel):
    """`xray serve`. The allowlist is the safety catch: the server scans only targets listed here (exact URL match),
    so a running X-Ray can't be pointed at someone else's server."""
    host: str = "127.0.0.1"                                  # loopback only unless changed on purpose
    port: int = 8765
    allowed_targets: list[str] = ["http://localhost:8000"]
    max_concurrent_scans: int = 1                            # one GPU-bound target: parallel scans skew latency
    allow_faults: bool = False                               # the server's --allow-faults: needed with faults.enabled
    max_queued_scans: int = 10
    manifests_dir: Path = Path("ground_truth")               # the only place the server reads manifests from (scores)
    db_path: Path = Path("runs/index.sqlite")


class FaultsConfig(BaseModel):
    """Docker fault injection (chaos probe). Off unless enabled; only containers named with `container_prefix` are
    ever touched, so it must be set (e.g. "myapp-") when enabled."""
    enabled: bool = False
    container_prefix: str = ""
    pause_s: float = 20.0          # how long a dependency stays paused while one request is in flight
    health_timeout_s: float = 600.0  # max wait for the target to be healthy again after a restart
    # container name -> role (api | llm | vector | other). Empty = guess roles from docker ps names (chaos.ROLES).
    roles: dict[str, str] = {}


class HardwareConfig(BaseModel):
    """What the operator knows about the machine serving the target's LLM. Unset = the llm probe skips its
    throughput-based size estimate."""
    bandwidth_gbs: float | None = None   # GPU memory bandwidth, GB/s (decode speed is bound by it)
    vram_gb: float | None = None         # GPU memory, GB: a model bigger than this is partly run from system RAM
    ram_bandwidth_gbs: float | None = None  # system RAM bandwidth, GB/s: decode speed of the part that spills to RAM


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="XRAY_", env_nested_delimiter="__", toml_file="xray.toml")

    target_url: str = "http://localhost:8000"
    adapter: AdapterConfig = AdapterConfig()
    faults: FaultsConfig = FaultsConfig()
    hardware: HardwareConfig = HardwareConfig()
    concurrency: int = 1        # >1 adds server-side queueing to every latency number on a single-GPU target
    rps: float = 2.0            # max request starts per second (retries count)
    timeout_s: float = 180.0    # first request may include an LLM cold load
    max_retries: int = 2        # on 5xx and timeouts only
    backoff_base_s: float = 1.0
    runs_dir: Path = Path("runs")
    cache_path: Path = Path(".xray_cache.sqlite")
    question_profile: str = "india_tax"  # built-in name (xray/profiles/<name>.toml) or path to a .toml
    corpus_dir: Path | None = None       # optional local copy of the target's public documents (probes may read it)
    target_name: str | None = None
    max_requests: int = 300              # per scan, attempts included; past it requests fail without being sent
    max_scan_s: float = 2700.0           # per scan wall time; past it requests fail without being sent
    server: ServerConfig = ServerConfig()

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        return init_settings, env_settings, TomlConfigSettingsSource(settings_cls)


PROFILES_DIR = Path(__file__).parent / "profiles"


PROBE_KEYS = ("topics", "multilingual")  # optional lists for the phase-B probes; not question groups


def load_profile(name_or_path: str) -> dict[str, list[str]]:
    """Question lists: `determinism`, plus groups whose names start with "in" (in corpus) or "ood" (not in corpus),
    plus optional PROBE_KEYS."""
    p = Path(name_or_path) if name_or_path.endswith(".toml") else PROFILES_DIR / f"{name_or_path}.toml"
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    bad = [k for k, v in data.items() if not (isinstance(v, list) and v and all(isinstance(q, str) for q in v))]
    groups = [k for k in data if k != "determinism" and k not in PROBE_KEYS]
    has_in, has_ood = any(k.startswith("in") for k in groups), any(k.startswith("ood") for k in groups)
    if bad or "determinism" not in data or not (has_in and has_ood) or any(not k.startswith(("in", "ood")) for k in groups):
        raise ValueError(f"{p}: need non-empty string lists `determinism`, `in*` and `ood*` groups; bad keys {bad}")
    return data
