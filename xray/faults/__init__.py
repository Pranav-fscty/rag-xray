"""Docker fault injection. X-Ray controls the target's infrastructure but may not look inside it, so the only docker
commands ever run are `docker ps` (container names and status) and pause/unpause/stop/start/restart of a container.
`run_docker` refuses anything else; tests/test_phase_b.py checks that no code under xray/ calls docker otherwise."""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

ACTIONS = ("pause", "unpause", "stop", "start", "restart")
PS_ARGS = ("--format", "{{.Names}}\t{{.Status}}")  # the only `docker ps` form allowed: names and status
RESTORE = {"pause": "unpause", "stop": "start", "restart": "start"}  # `start` on a running container is a no-op
ONE_OFF = re.compile(r"-run-[0-9a-f]+$")  # `docker compose run` containers: someone else's one-off job, never touched

Runner = Callable[..., Awaitable[str]]


async def run_docker(*args: str) -> str:
    """`docker <args>` for the allowed subcommands only; returns stdout, raises on a non-zero exit."""
    if not (args and (args[0] in ACTIONS and len(args) == 2 or tuple(args) == ("ps", *PS_ARGS))):
        raise PermissionError(f"docker {' '.join(args)!r} is not allowed (black-box rule)")
    proc = await asyncio.create_subprocess_exec("docker", *args, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode:
        raise RuntimeError(f"docker {args[0]} {args[1:]} failed ({proc.returncode}): {err.decode(errors='replace')[:300]}")
    return out.decode(errors="replace")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FaultInjector:
    """`async with inj.inject("pause", name) as window:` applies a fault and ALWAYS restores the container on exit.
    While it is active, client.fault_id is set, so every trace of a request sent in the window carries it. Windows
    {fault_id, action, container, started_at, ended_at, ...} go to runs/<run_id>/faults.jsonl (if the client traces)."""

    def __init__(self, settings, client=None, runner: Runner = run_docker):
        self.prefix = settings.faults.container_prefix
        if not self.prefix:
            raise ValueError("faults.container_prefix must be set (only containers with that prefix are touched)")
        self.client, self.runner = client, runner
        traces = getattr(client, "traces", None)
        self.path: Path | None = traces.path.parent / "faults.jsonl" if traces else None
        self.windows: list[dict] = []

    async def containers(self) -> dict[str, str]:
        """name -> status of running/stopped containers with our prefix, one-off `run` containers excluded."""
        out = await self.runner("ps", *PS_ARGS)
        rows = (line.split("\t", 1) for line in out.splitlines() if line.strip())
        return {r[0]: (r[1] if len(r) > 1 else "") for r in rows
                if r[0].startswith(self.prefix) and not ONE_OFF.search(r[0])}

    @asynccontextmanager
    async def inject(self, action: str, container: str):
        if action not in RESTORE:
            raise ValueError(f"unknown fault action {action!r}")
        if not container.startswith(self.prefix):
            raise PermissionError(f"{container!r} does not start with faults.container_prefix {self.prefix!r}")
        w = {"fault_id": "f-" + uuid.uuid4().hex[:8], "action": action, "container": container,
             "started_at": _now(), "ended_at": None}
        prev = getattr(self.client, "fault_id", None)  # faults may nest: restore the outer one on exit
        if self.client is not None:
            self.client.fault_id = w["fault_id"]
        failed = False
        try:
            await self.runner(action, container)
            yield w
        except BaseException:
            failed = True
            raise
        finally:
            try:
                await self.runner(RESTORE[action], container)
            except Exception as e:  # record it; raise it only if nothing else is already propagating
                w["restore_error"] = str(e)
                if not failed:
                    raise
            finally:
                if self.client is not None:
                    self.client.fault_id = prev
                w["ended_at"] = _now()
                self.windows.append(w)
                self.save()

    def save(self) -> None:
        """(Re)write faults.jsonl from all windows, e.g. after a probe added "observed" results to one."""
        if self.path:
            self.path.write_text("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in self.windows),
                                 encoding="utf-8")
