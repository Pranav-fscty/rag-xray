# Audit (post-release cleanup, 2026-12-06)

Scope: the working tree and the full git history of every branch and tag of the development repository
(`git log --all -p`), now a private archive. `gitleaks` isn't
installed here, so the scan used a regex set covering the common token shapes:
- OpenAI `sk-`, GitHub `ghp_` / `github_pat_`, AWS `AKIA`, Slack `xox?-`, Google `AIza`, Hugging Face `hf_`;
- PEM private keys;
- `api_key` / `secret` / `password` assigned a quoted literal.

## Results
| check | working tree | history |
|---|---|---|
| secrets / tokens | none | none |
| files over 5 MB | none (largest: the bundled tiktoken encoding, 1.6 MB) | none |
| absolute local paths (`D:\Projects\...`, `C:\Users\...`) | none (the last two were replaced with placeholders during this cleanup) | present, see below |
| personal info | none | commit author email, see below |

## Known and accepted (no file-content rewrite)
Old file contents are never rewritten, so these stay in old commits. (On 2026-12-07 only the commit *messages*
were rewritten, at the owner's request, to drop co-author trailers; every tree is unchanged. DECISIONS 79.)
- **Absolute local paths** (`D:\Projects\...` directories of the author's machine) appear in old versions of
  `PROGRESS.md`, `BLOCKED.md`, `DECISIONS.md`, `README.md`, `scripts/demo.ps1`, `CLEANUP_PROGRESS.md` and
  `docs/history/v1.0-BLOCKED.md`. They are directory names on a dev machine, not credentials. The current files
  use placeholders.
- **Commit author email.** Commits up to this cleanup carry the author's personal email address. From this cleanup
  on, the repo-local `user.email` is the GitHub noreply address, so new commits don't add to it.
