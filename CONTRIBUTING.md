# Contributing

## Setup

You need [uv](https://docs.astral.sh/uv/) and [gitleaks](https://github.com/gitleaks/gitleaks).

```bash
uv sync
uv run pre-commit install
```

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Workflow

- `main` always works. Use one branch per task: `feat/...`, `fix/...` or `docs/...`.
- Write commits in English using [Conventional Commits](https://www.conventionalcommits.org/).
- In the pull request, say what changed and how you checked it. Do not merge while checks fail.
- Never force-push or rewrite published history.

## What must stay out of git

Secrets, personal data, local paths, logs, model weights, datasets and engine binaries.

If a secret was committed, revoke it first. Deleting the file is not enough.

For third-party code, data or piece sets, check the license and add the source to
[docs/licenses.md](docs/licenses.md).

## Fair play

We do not accept features that play from regular accounts, automate clicks on third-party chess
sites, evade anti-cheat systems or hide that a program is playing.

By contributing you agree to license your work under AGPL-3.0-or-later.
