import sys
import traceback
from importlib.metadata import version as pkg_version
from pathlib import Path

import openai
import typer

from bloatbench import config
from bloatbench.adapters.command import CommandAgent
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.display import print_side_by_side, run_table
from bloatbench.providers.client import Client, run_namespace
from bloatbench.runner.sandbox import (
    DockerError,
    build_images,
    read_files,
    run_hidden_tests,
    run_task,
)
from bloatbench.scoring.scope import scope_check
from bloatbench.scoring.score import score
from bloatbench.tasks.loader import load_task

app = typer.Typer(no_args_is_help=True)
TASKS = Path("tasks")


def judge_option(i: int, flag: str, what: str):
    return typer.Option(config.JUDGE[i], flag, help=f"{what} for the scope check.")


def check_provider(provider: str, flag: str) -> None:
    if provider not in config.PROVIDERS:
        raise typer.BadParameter(f"unknown provider {provider!r}", param_hint=flag)


def scope(cache: Cache, judge: tuple[str, str], run_id: int, task, files: dict[str, str]):
    """Run the scope check; a judge failure skips it, so the run's other scores are kept."""
    namespace = f"scope/{task.id}/{task.language}/{run_id}"
    starter = read_files(task.path / "starter")
    try:
        return scope_check(cache, judge, namespace, task.prompt, starter, files)
    except openai.APIError as e:
        typer.echo(f"scope check skipped: {judge[0]} {judge[1]}: {e}", err=True)
        return {}, {}


@app.callback()
def main():
    """Measure how much code AI coding agents write compared with what a task needs."""
    # Agents write characters a redirected Windows stdout can't encode; don't crash on them.
    sys.stdout.reconfigure(errors="replace")


@app.command()
def run(
    task_dir: Path,
    model: str = typer.Option(..., help="Model name, as the provider spells it."),
    provider: str = typer.Option("openai", help=f"One of: {', '.join(config.PROVIDERS)}."),
    agent: str = typer.Option(
        "bloatbench",
        help="'bloatbench' (built-in loop) or a command, e.g. 'aider --yes --message {prompt}'.",
    ),
    attempt: int = typer.Option(1, help="Attempt number. Repeat it to resume a crashed attempt."),
    judge_provider: str = judge_option(0, "--judge-provider", "Provider"),
    judge_model: str = judge_option(1, "--judge-model", "Model"),
):
    """Run an agent on one task, run the hidden tests, score a pass, and log the run."""
    check_provider(provider, "--provider")
    check_provider(judge_provider, "--judge-provider")
    try:
        task = load_task(task_dir)
        cache = Cache(config.DB_PATH)
        if agent == "bloatbench":
            namespace = run_namespace(task.id, task.language, agent, model, attempt)
            runner = ModelAgent(Client(provider, cache, namespace), model, task.image)
        else:
            runner = CommandAgent(agent)
        if logged := cache.find_run(task.id, task.language, runner.name, model, attempt):
            typer.echo(f"Attempt {attempt} is already logged; use --attempt for a new one.")
            typer.echo(run_table([logged]))
            return

        result = run_task(task, runner)
        scores, removable = score(task, result.files) if result.passed else ({}, {})
        a = result.agent
        run_id = cache.add_run(
            task.id,
            task.language,
            runner.name,
            model,
            a.turns,
            a.tokens,
            a.cost,
            result.passed,
            a.finished,
            a.invalid_tool_calls,
            attempt,
        )
        cache.add_files(run_id, result.files)
        unrequested = {}
        if result.passed:
            extra, unrequested = scope(
                cache, (judge_provider, judge_model), run_id, task, result.files
            )
            scores |= extra
        cache.set_scores(run_id, scores, removable, unrequested)
        logged = cache.find_run(task.id, task.language, runner.name, model, attempt)
        typer.echo(run_table([logged]))
        if not result.passed:
            typer.echo(result.test_output[-2000:])
    except openai.APIStatusError as e:
        reason = " ".join(e.response.text.split())  # Gemini puts the real reason in the body
        typer.echo(f"{provider} {model}: HTTP {e.status_code}: {reason}", err=True)
        raise typer.Exit(1) from None
    except DockerError as e:
        typer.echo(f"Docker failed, nothing was logged: {e}", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt:  # Typer exits silently on Ctrl-C
        typer.echo("Interrupted. Run the same command again to resume.", err=True)
        raise typer.Exit(130) from None
    except Exception:
        typer.echo(f"Run failed: {traceback.format_exc(limit=-1)}", err=True)
        raise typer.Exit(1) from None


@app.command()
def report():
    """Show all logged runs as a table."""
    runs = Cache(config.DB_PATH).runs()
    typer.echo(run_table(runs) if runs else "No runs yet.")


@app.command()
def show(run_id: int):
    """Show a run's scores, and its files next to the reference with removable lines marked."""
    cache = Cache(config.DB_PATH)
    run = next((r for r in cache.runs() if r["id"] == run_id), None)
    if run is None:
        raise typer.BadParameter(f"no run {run_id}; see `bloatbench report`")
    typer.echo(run_table([run]) + "\n")
    for name, value in run["scores"].items():
        typer.echo(f"{name:24}{value:g}")

    files = cache.files(run_id)
    if not files:
        typer.echo("This run was logged before files were saved.")
        return
    task = load_task(TASKS / run["task"] / run["language"])
    starter, reference = read_files(task.path / "starter"), read_files(task.path / "reference")
    removable = cache.marked_lines(run_id, "removable")
    unrequested = cache.marked_lines(run_id, "unrequested")
    for path, text in files.items():
        if text != starter.get(path):
            marks = removable.get(path, []), unrequested.get(path, [])
            print_side_by_side(path, text, reference.get(path, ""), *marks)


@app.command()
def rescore(
    judge_provider: str = judge_option(0, "--judge-provider", "Provider"),
    judge_model: str = judge_option(1, "--judge-model", "Model"),
):
    """Score every passing run with saved files again, e.g. after the scoring has changed."""
    check_provider(judge_provider, "--judge-provider")
    cache = Cache(config.DB_PATH)
    # From saved token usage, so a price added after a run was logged now applies to it.
    # A cost that can't be computed (a command agent, no price) stays as logged.
    for r in cache.runs():
        ns = run_namespace(r["task"], r["language"], r["agent"], r["model"], r["attempt"])
        if (usd := cache.call_cost(ns, r["model"])) is not None:
            cache.set_cost(r["id"], usd)
    runs = [r for r in cache.runs() if r["passed"] and cache.files(r["id"])]
    try:
        for run in runs:
            typer.echo(f"rescoring run {run['id']}", err=True)
            task, files = load_task(TASKS / run["task"] / run["language"]), cache.files(run["id"])
            # The hidden tests may have changed too; without a pass, nothing would look removable.
            if run_hidden_tests(task, files).returncode != 0:
                typer.echo(f"Run {run['id']} fails the current hidden tests; scores not changed.")
                continue
            scores, removable = score(task, files)
            extra, unrequested = scope(cache, (judge_provider, judge_model), run["id"], task, files)
            cache.set_scores(run["id"], scores | extra, removable, unrequested)
    except DockerError as e:
        typer.echo(f"Docker failed, remaining runs not rescored: {e}", err=True)
        raise typer.Exit(1) from None
    ids = {r["id"] for r in runs}
    rescored = [r for r in cache.runs() if r["id"] in ids]
    typer.echo(run_table(rescored) if runs else "No passing runs with saved files.")


@app.command("build-images")
def build_images_cmd(dockerfiles: Path = Path("docker")):
    """Build the task images (bloatbench-<name>) from docker/<name>.Dockerfile."""
    build_images(dockerfiles)


@app.command()
def version():
    """Print the BloatBench version."""
    typer.echo(pkg_version("bloatbench"))
