"""Probe interface + auto-registry. Any Probe subclass in a module under xray/probes/ is picked up by discover()."""
from __future__ import annotations

import importlib
import pkgutil
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from xray.client import XrayClient
    from xray.findings import Finding

REGISTRY: dict[str, type[Probe]] = {}


class Probe:
    name: ClassVar[str]
    version: ClassVar[str]
    properties_targeted: ClassVar[tuple[str, ...]]
    order: ClassVar[int] = 0  # run position among non-fault probes (higher = later; ties keep the given order)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if REGISTRY.get(cls.name, cls) is not cls:
            raise ValueError(f"duplicate probe name {cls.name!r}")
        REGISTRY[cls.name] = cls

    async def run(self, client: XrayClient) -> list[Finding]:
        raise NotImplementedError


def discover() -> dict[str, type[Probe]]:
    import xray.probes as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{m.name}")
    return REGISTRY
