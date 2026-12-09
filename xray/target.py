"""Target config: one YAML file describes a RAG HTTP service, so X-Ray can scan it without code changes.

`load_target(path)` validates the YAML against `TargetConfig` (unknown keys are errors) and returns `Settings`.
The request template, JSONPaths and fault roles are translated into the existing `AdapterConfig` / `FaultsConfig`,
so a config that describes the old xray.toml setup produces byte-identical requests (and replay keys)."""
from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from xray.config import AdapterConfig, FaultsConfig, HardwareConfig, Settings

QUESTION = "{question}"
ROLE_MAP = {"api": "api", "llm_server": "llm", "vector_store": "vector", "control": "other"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ask(_Strict):
    method: Literal["POST", "PUT", "PATCH"] = "POST"
    path: str = "/ask"
    body: dict[str, Any] = Field(default_factory=lambda: {"question": QUESTION},
                                 description='JSON request template; exactly one string value must be "{question}"')
    answer: str = Field(description="JSONPath of the answer text in the reply, e.g. $.answer or $.data.reply")
    citations: str | None = Field(None, description="JSONPath of the citation list; omit if the target has none")
    citation_id_fields: list[str] | None = Field(None, description="fields that identify a citation (default: all)")
    stream_text: str | None = Field(None, description="JSONPath of the text piece in each streamed event")

    @field_validator("answer", "citations", "stream_text")
    @classmethod
    def _jsonpath(cls, v: str | None) -> str | None:
        if v is not None:
            jsonpath_to_dotted(v)
        return v

    @field_validator("body")
    @classmethod
    def _one_placeholder(cls, v: dict) -> dict:
        n = len(_placeholder_paths(v))
        if n != 1:
            raise ValueError(f'request body must contain exactly one value "{QUESTION}" (found {n})')
        return v


class Hardware(_Strict):
    gpu_vram_gb: float | None = None
    gpu_mem_bandwidth_gbps: float | None = None
    ram_bandwidth_gbps: float | None = None


class Faults(_Strict):
    enabled: bool = False
    container_prefix: str = ""
    roles: dict[Literal["api", "llm_server", "vector_store", "control"], str | list[str]] = {}
    pause_s: float = 20.0
    health_timeout_s: float = 600.0

    @model_validator(mode="after")
    def _prefix(self) -> Faults:
        if self.enabled and not self.container_prefix:
            raise ValueError("faults.enabled needs faults.container_prefix (only containers with it are touched)")
        bad = [n for n in self.container_names() if not n.startswith(self.container_prefix)]
        if bad:
            raise ValueError(f"faults.roles containers {bad} don't start with container_prefix {self.container_prefix!r}")
        return self

    def container_names(self) -> dict[str, str]:
        """container -> internal role (api | llm | vector | other)."""
        out = {}
        for r, names in self.roles.items():
            for n in [names] if isinstance(names, str) else names:
                out[n] = ROLE_MAP[r]
        return out


class TargetConfig(_Strict):
    name: str
    base_url: str
    ask: Ask
    health_path: str | None = "/health"
    rate_limit_rps: float = Field(2.0, gt=0, le=2.0, description="request starts per second (X-Ray caps it at 2)")
    concurrency: int = Field(1, ge=1, le=1, description="in-flight requests (X-Ray keeps it at 1)")
    timeout_s: float = 180.0
    max_retries: int = Field(2, ge=0, le=5)
    cache: Literal["never_read", "read"] = Field(
        "never_read", description="never_read: every request goes to the target; read: reuse earlier replies for the "
                                  "same request (only safe if the deployment behind base_url hasn't changed)")
    questions: str = Field("india_tax", description="built-in question profile name, or a .toml path (relative to "
                                                    "this file)")
    hardware: Hardware = Hardware()
    corpus_dir: str | None = Field(None, description="local copy of the target's public documents (relative to this file)")
    faults: Faults = Faults()
    max_requests: int = Field(300, ge=1, le=300)
    max_scan_minutes: float = Field(45, gt=0, le=45)

    @field_validator("base_url")
    @classmethod
    def _url(cls, v: str) -> str:
        u = urlsplit(v)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"base_url must be http(s)://host[:port], got {v!r}")
        return v.rstrip("/")


def jsonpath_to_dotted(path: str) -> str:
    """$.a.b[0]['c'] -> a.b.0.c. Only plain member and index steps (no wildcards, filters or recursion)."""
    if not path.startswith("$"):
        raise ValueError(f"JSONPath must start with $: {path!r}")
    parts, rest = [], path[1:]
    step = re.compile(r"\.([A-Za-z_][\w-]*)|\[(\d+)\]|\['([^']+)'\]|\[\"([^\"]+)\"\]")
    while rest:
        m = step.match(rest)
        if not m:
            raise ValueError(f"unsupported JSONPath {path!r} (use $.a.b[0] or $['a'])")
        parts.append(next(g for g in m.groups() if g is not None))
        rest = rest[m.end():]
    if not parts:
        raise ValueError(f"JSONPath {path!r} selects the whole reply")
    return ".".join(parts)


def _placeholder_paths(obj: Any, prefix: str = "") -> list[str]:
    if obj == QUESTION:
        return [prefix]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _placeholder_paths(v, f"{prefix}.{k}" if prefix else str(k))]
    return []


def _without(obj: dict, dotted: str) -> dict:
    """Copy of the template with the placeholder removed (the rest is sent as-is with every question)."""
    head, _, rest = dotted.partition(".")
    out = {k: v for k, v in obj.items() if k != head}
    if rest:
        sub = _without(obj[head], rest)
        if sub:
            out[head] = sub
    return out


def to_settings(cfg: TargetConfig, base_dir: Path) -> Settings:
    qfield = _placeholder_paths(cfg.ask.body)[0]
    adapter = AdapterConfig(
        ask_method=cfg.ask.method, ask_path=cfg.ask.path, question_field=qfield,
        extra_body=_without(cfg.ask.body, qfield),
        answer_path=jsonpath_to_dotted(cfg.ask.answer),
        citations_path=jsonpath_to_dotted(cfg.ask.citations) if cfg.ask.citations else None,
        stream_text_path=jsonpath_to_dotted(cfg.ask.stream_text) if cfg.ask.stream_text else None,
        health_path=cfg.health_path, citation_id_fields=cfg.ask.citation_id_fields)
    q = cfg.questions
    profile = str((base_dir / q).resolve()) if q.endswith(".toml") else q
    corpus = (base_dir / cfg.corpus_dir).resolve() if cfg.corpus_dir else None
    f, h = cfg.faults, cfg.hardware
    # model_validate, not Settings(...): a target file is the whole config, so xray.toml / XRAY_* must not leak in
    return Settings.model_validate(dict(
        target_url=cfg.base_url, target_name=cfg.name, adapter=adapter,
        faults=FaultsConfig(enabled=f.enabled, container_prefix=f.container_prefix, pause_s=f.pause_s,
                            health_timeout_s=f.health_timeout_s, roles=f.container_names()),
        hardware=HardwareConfig(bandwidth_gbs=h.gpu_mem_bandwidth_gbps, vram_gb=h.gpu_vram_gb,
                                ram_bandwidth_gbs=h.ram_bandwidth_gbps),
        concurrency=cfg.concurrency, rps=cfg.rate_limit_rps, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries,
        question_profile=profile, corpus_dir=corpus, max_requests=cfg.max_requests,
        max_scan_s=cfg.max_scan_minutes * 60))


def load_target(path: str | Path, base_dir: Path | None = None) -> tuple[TargetConfig, Settings]:
    """base_dir: what relative paths in the file are relative to (default: the file's directory)."""
    p = Path(path)
    cfg = TargetConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
    return cfg, to_settings(cfg, base_dir or p.parent)


def is_private(url: str) -> bool:
    """True if every address the host resolves to is loopback, private (RFC 1918 / ULA) or link-local."""
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        addrs = {str(a[4][0]) for a in socket.getaddrinfo(host, None)}
    except OSError:
        return False  # can't resolve: can't show it's ours
    return bool(addrs) and all(_private_ip(a) for a in addrs)


def _private_ip(a: str) -> bool:
    ip = ipaddress.ip_address(a.split("%")[0])
    return ip.is_loopback or ip.is_private or ip.is_link_local
