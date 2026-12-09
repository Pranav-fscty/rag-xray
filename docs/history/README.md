# History

How the project got to v1.0. The current state is in [../../STATUS.md](../../STATUS.md); results in
[../RESULTS.md](../RESULTS.md); every design decision, numbered, in [../../DECISIONS.md](../../DECISIONS.md).

| file | what |
|---|---|
| [STATUS-through-v1.0.md](STATUS-through-v1.0.md) | the status page as it stood at v1.0.0: the v1.0 run's scan list and every docker command, then the probe-v3 (2026-12-04) and phase-B (2026-11-21) status sections |
| [v1.0-PROGRESS.md](v1.0-PROGRESS.md) | the v1.0 run's progress log, including the full task brief it followed |
| [v1.0-BLOCKED.md](v1.0-BLOCKED.md) | the one blocker of the v1.0 run (a machine restart during Phase 4), resolved the same day |
| [AUDIT.md](AUDIT.md) | post-release audit: secrets scan and absolute local paths found in git history (known and accepted) |

Phases, in order: A (harness + baseline probe) → A2 (fixes, first live runs) → B (guessing probes, docker fault
injection) → scoring + dashboard → probe v2 and v3 → v1.0 (config-driven tool, held-out evaluation) → v1.1 cleanup.
