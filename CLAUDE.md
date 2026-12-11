# BloatBench

BloatBench measures how much code AI coding agents write compared with what a task needs, and helps them write less. Pitch: give an agent a problem that 20 lines can solve, and measure how much it actually builds.

This is a portfolio project for AI engineering and backend roles. It must work end to end, look finished, and every number it reports must come from real, logged runs.

## Architecture

One core engine (a Python package) does all the work. Everything else is a thin layer over it.

Core engine:
1. **Task suite**: 10 problems, each ported to Python, TypeScript and Go (30 tasks). Types: 3 simple, 3 tempting, 2 fix-a-bug, 2 use-what's-there.
2. **Sandbox runner**: one fresh Docker container per run; the agent works in a copy of the task's starter files.
3. **Scorer**: only runs that pass the hidden tests are scored.
   - Line ratio: agent lines / reference lines (no blank lines or comments)
   - Extras: new files, dependencies, classes the task did not ask for
   - Removable code: delete each added block (tree-sitter), rerun tests; a block whose removal still passes is removable
   - Scope check: one LLM call compares the request with the diff and returns JSON listing unrequested features
   - Bloat Score 0-100 from a documented formula
4. **Results store**: SQLite. Every API call and every run is cached; runs resume after a crash.

Surfaces:
- **CLI** (`bloatbench run | compare | report | submit`), published to PyPI
- **MCP server** with a `check_bloat` tool so agents can check their own changes
- **GitHub Action** that comments on PRs (removable changed blocks, extras, optional scope check). Comments only; failing the check is opt-in.
- **FastAPI backend + leaderboard site**: results API, `submit` endpoint, job queue

## Agent adapters

BloatBench must not depend on any one agent. Contract: create a sandbox folder with the starter files, run the agent there with the task prompt, score what is left when it exits.
- **Command adapter**: any CLI agent via a template, e.g. `aider --yes --message {prompt}`, `gemini -p {prompt}`
- **Model adapter**: BloatBench's own agent loop over any OpenAI-compatible API; max 8 turns per task
- **Python adapter**: a small `Agent` base class for custom setups

## Models and budget (hard constraints)

Budget is tiny. Treat every paid call as precious.

| Provider | Base URL style | Budget | Use |
|---|---|---|---|
| OpenAI (mini model) | OpenAI | $5 total | Main benchmark runs |
| Vercel AI Gateway | OpenAI-compatible | ~$5/month free credit | Scope judge; a few Claude Code runs |
| Gemini (AI Studio key) | OpenAI-compatible | free, few requests/day | Comparison subset |
| Groq (gpt-oss-120b) | OpenAI-compatible | free, few requests/day | Comparison subset |
| Ollama (optional) | OpenAI-compatible | free, local | Development runs |

Rules:
- One OpenAI-compatible client for all providers; adding a provider = one config entry.
- Every model call goes through the SQLite cache. Never make the same paid call twice.
- Unit tests never call a real API. Use recorded fixtures or a fake client.
- Respect `--max-requests` and stop cleanly with a resumable state.
- Keys come from `.env` (never commit it). Provide `.env.example`.

## Repository layout

```
pyproject.toml
src/bloatbench/
  cli.py               # Typer app
  config.py            # providers, models, settings from .env
  cache.py             # SQLite store: api_calls, runs, scores
  providers/client.py  # OpenAI-compatible client with caching and retries
  adapters/            # base.py, command.py, model.py
  agent/loop.py        # BloatBench's own agent loop (tool calls: read, write, list, run tests)
  runner/sandbox.py    # Docker container per run
  tasks/loader.py      # reads task.yaml files
  scoring/             # lines.py, extras.py, removable.py, scope.py, score.py
  parsing/             # tree-sitter setup + queries/{python,typescript,go}.scm
tasks/<problem>/<language>/
  task.yaml            # language, image, test_command, reference, type
  prompt.md
  starter/             # files the agent starts with
  reference/           # minimal human-written solution
  tests/               # hidden tests, copied in only at scoring time
tests/                 # BloatBench's own tests
```

Example `task.yaml`:
```yaml
id: email-validator
type: simple
language: go
image: golang:1.23
test_command: go test ./...
reference: reference/solution.go
```

## Conventions

- Python 3.11+, type hints, `ruff` for lint and format, `pytest` for tests.
- Keep modules small and the code minimal. This is a tool about bloat; its own code must not be bloated. No speculative abstractions, no unrequested features.
- Hidden tests are never visible to the agent during a run.
- Reference solutions are the shortest sensible solution, not code golf.
- Log every run with: task, language, agent, model, turns, tokens, cost, pass/fail, all scores.

## Roadmap

- Week 1: repo setup, adapters, cached client, CLI skeleton, task.yaml format, agent loop, Docker runner, tree-sitter parsing, 10 Python problems, all scoring checks, OpenAI cost per run measured, first results.
- Week 2: port problems to TypeScript and Go, hand-label 30 diffs for the scope judge, full runs, MCP server, before/after experiment, real agent tools (Gemini CLI, Aider, Codex CLI subset, Claude Code via Vercel), PyPI release.
- Week 3: GitHub Action, FastAPI backend and leaderboard, README with demo GIF, demo repo, blog post, launch.

Work in small steps. After each step: run the tests, show what changed, and stop for review.