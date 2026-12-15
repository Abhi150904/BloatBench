import sys
import traceback
from fnmatch import fnmatch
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
    check_docker,
    read_files,
    run_hidden_tests,
    run_task,
)
from bloatbench.scoring.scope import scope_check
from bloatbench.scoring.score import score
from bloatbench.tasks.loader import load_task, load_tasks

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


def run_one(task, model: str, provider: str, agent: str, attempt: int, judge: tuple[str, str]):
    """Run an agent on one task, score a pass and log it, unless the attempt is already logged.

    Returns the logged run, and the end of the test output if the run failed ("" otherwise).
    """
    cache = Cache(config.DB_PATH)
    if agent == "bloatbench":
        namespace = run_namespace(task.id, task.language, agent, model, attempt)
        runner = ModelAgent(Client(provider, cache, namespace), model, task.image)
    else:
        runner = CommandAgent(agent)
    if logged := cache.find_run(task.id, task.language, runner.name, model, attempt):
        typer.echo(f"{task.id}: attempt {attempt} is already logged; use --attempt for a new one.")
        return logged, ""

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
        result.test_output[-TEST_OUTPUT:],
    )
    cache.add_files(run_id, result.files)
    unrequested = {}
    if result.passed:
        extra, unrequested = scope(cache, judge, run_id, task, result.files)
        scores |= extra
    cache.set_scores(run_id, scores, removable, unrequested)
    logged = cache.find_run(task.id, task.language, runner.name, model, attempt)
    return logged, "" if result.passed else result.test_output[-SHOWN_OUTPUT:]


def failure_message(error: Exception, provider: str, model: str) -> str:
    """One line on why a run stopped before it was logged. Call it inside `except`."""
    if isinstance(error, openai.APIStatusError):
        reason = " ".join(error.response.text.split())  # Gemini puts the real reason in the body
        return f"{provider} {model}: HTTP {error.status_code}: {reason}"
    if isinstance(error, DockerError):
        return f"Docker failed, nothing was logged: {error}"
    return f"Run failed: {traceback.format_exc(limit=-1)}"


INTERRUPTED = "Interrupted. Run the same command again to resume."
TEST_OUTPUT, SHOWN_OUTPUT = 20_000, 2_000  # characters of hidden-test output saved, printed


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
        check_docker()  # before any paid call: the hidden tests need Docker
        task = load_task(task_dir)
        logged, output = run_one(
            task, model, provider, agent, attempt, (judge_provider, judge_model)
        )
    except KeyboardInterrupt:  # Typer exits silently on Ctrl-C
        typer.echo(INTERRUPTED, err=True)
        raise typer.Exit(130) from None
    except Exception as e:
        typer.echo(failure_message(e, provider, model), err=True)
        raise typer.Exit(1) from None
    typer.echo(run_table([logged]))
    if output:
        typer.echo(output)


@app.command("run-all")
def run_all(
    model: str = typer.Option(..., help="Model name, as the provider spells it."),
    provider: str = typer.Option("openai", help=f"One of: {', '.join(config.PROVIDERS)}."),
    attempt: int = typer.Option(1, help="Attempt number. Repeat it to resume a crashed attempt."),
    tasks: str = typer.Option("*", help="Only task ids matching this pattern, e.g. 'slug*'."),
):
    """Run the built-in agent on every task in turn, then show the report for those runs.

    Attempts already logged are skipped, and a task that errors doesn't stop the others.
    """
    check_provider(provider, "--provider")
    selected = [t for t in load_tasks(TASKS) if fnmatch(t.id, tasks)]
    if not selected:
        raise typer.BadParameter(f"no task id matches {tasks!r}", param_hint="--tasks")
    try:
        check_docker()  # before any paid call: the hidden tests need Docker
    except DockerError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    logged, errors = [], 0
    for n, task in enumerate(selected, 1):
        typer.echo(f"[{n}/{len(selected)}] {task.id}/{task.language}", err=True)
        try:
            logged.append(run_one(task, model, provider, "bloatbench", attempt, config.JUDGE)[0])
        except KeyboardInterrupt:
            typer.echo(INTERRUPTED, err=True)
            break
        except Exception as e:
            errors += 1
            typer.echo(f"{task.id}: {failure_message(e, provider, model)}", err=True)
    typer.echo(run_table(logged) if logged else "No runs logged.")
    if errors:
        typer.echo(f"{errors} of {len(selected)} tasks stopped with an error.", err=True)
    if errors or len(logged) + errors < len(selected):  # an error, or Ctrl-C
        raise typer.Exit(1)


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
    if not run["passed"] and run["test_output"]:
        typer.echo(f"\nHidden test output (end):\n{run['test_output'][-SHOWN_OUTPUT:]}")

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
    """Score every passing run with saved files again, e.g. after the scoring has changed.

    Failed runs with saved files are tested again too; one that now passes is marked passed
    and scored.
    """
    check_provider(judge_provider, "--judge-provider")
    cache = Cache(config.DB_PATH)
    # From saved token usage, so a price added after a run was logged now applies to it.
    # A cost that can't be computed (a command agent, no price) stays as logged.
    for r in cache.runs():
        ns = run_namespace(r["task"], r["language"], r["agent"], r["model"], r["attempt"])
        if (usd := cache.call_cost(ns, r["model"])) is not None:
            cache.set_cost(r["id"], usd)
    runs = [r for r in cache.runs() if cache.files(r["id"])]
    try:
        for run in runs:
            typer.echo(f"rescoring run {run['id']}", err=True)
            task, files = load_task(TASKS / run["task"] / run["language"]), cache.files(run["id"])
            # The hidden tests may have changed too; without a pass, nothing would look removable.
            tests = run_hidden_tests(task, files)
            if not run["passed"]:
                cache.set_result(run["id"], tests.returncode == 0, tests.stdout[-TEST_OUTPUT:])
                if tests.returncode != 0:
                    continue
                typer.echo(f"Run {run['id']} now passes the hidden tests: marked passed.")
            elif tests.returncode != 0:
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
    typer.echo(run_table(rescored) if runs else "No runs with saved files.")


@app.command("build-images")
def build_images_cmd(dockerfiles: Path = Path("docker")):
    """Build the task images (bloatbench-<name>) from docker/<name>.Dockerfile."""
    build_images(dockerfiles)


@app.command()
def version():
    """Print the BloatBench version."""
    typer.echo(pkg_version("bloatbench"))
