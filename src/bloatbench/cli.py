from importlib.metadata import version as pkg_version
from pathlib import Path

import openai
import typer

from bloatbench import config
from bloatbench.adapters.command import CommandAgent
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.providers.client import Client, run_namespace
from bloatbench.runner.sandbox import build_images, run_task
from bloatbench.tasks.loader import load_task

app = typer.Typer(no_args_is_help=True)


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
):
    """Run an agent on one task, run the hidden tests, and log the run."""
    if provider not in config.PROVIDERS:
        raise typer.BadParameter(f"unknown provider {provider!r}", param_hint="--provider")
    task = load_task(task_dir)
    cache = Cache(config.DB_PATH)
    if agent == "bloatbench":
        namespace = run_namespace(task.id, task.language, agent, model, attempt)
        runner = ModelAgent(Client(provider, cache, namespace), model, task.image)
    else:
        runner = CommandAgent(agent)

    try:
        result = run_task(task, runner)
    except openai.APIStatusError as e:
        reason = " ".join(e.response.text.split())  # Gemini puts the real reason in the body
        typer.echo(f"{provider} {model}: HTTP {e.status_code}: {reason}", err=True)
        raise typer.Exit(1) from None
    a = result.agent
    cache.add_run(
        task.id,
        task.language,
        runner.name,
        model,
        a.turns,
        a.tokens,
        a.cost,
        result.passed,
        a.finished,
    )
    status = "pass" if result.passed else "fail"
    limit = "  (hit turn limit)" if a.finished is False else ""
    typer.echo(f"{task.id}/{task.language}  {status}  turns={a.turns}{limit} tokens={a.tokens}")
    if not result.passed:
        typer.echo(result.test_output[-2000:])


@app.command()
def report():
    """Show logged runs and their scores."""
    runs = Cache(config.DB_PATH).runs()
    if not runs:
        typer.echo("No runs yet.")
    for r in runs:
        status = "pass" if r["passed"] else "fail"
        if r["finished"] == 0:
            status += " (hit turn limit)"
        scores = " ".join(f"{k}={v:g}" for k, v in r["scores"].items())
        typer.echo(
            f"{r['task']}/{r['language']}  {r['agent']}  {r['model']}  {status}"
            f"  turns={r['turns']} tokens={r['tokens']} cost=${r['cost']:.4f}  {scores}".rstrip()
        )


@app.command("build-images")
def build_images_cmd(dockerfiles: Path = Path("docker")):
    """Build the task images (bloatbench-<name>) from docker/<name>.Dockerfile."""
    build_images(dockerfiles)


@app.command()
def version():
    """Print the BloatBench version."""
    typer.echo(pkg_version("bloatbench"))
