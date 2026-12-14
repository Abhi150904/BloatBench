import traceback
from importlib.metadata import version as pkg_version
from pathlib import Path

import openai
import typer

from bloatbench import config
from bloatbench.adapters.command import CommandAgent
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.providers.client import Client, run_namespace
from bloatbench.runner.sandbox import DockerError, build_images, run_task
from bloatbench.scoring.score import score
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
    """Run an agent on one task, run the hidden tests, score a pass, and log the run."""
    if provider not in config.PROVIDERS:
        raise typer.BadParameter(f"unknown provider {provider!r}", param_hint="--provider")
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
            typer.echo(_run_line(logged))
            return

        result = run_task(task, runner)
        scores = score(task, result.files) if result.passed else {}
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
        cache.add_scores(run_id, scores)
        typer.echo(_run_line(cache.find_run(task.id, task.language, runner.name, model, attempt)))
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
    """Show logged runs and their scores."""
    runs = Cache(config.DB_PATH).runs()
    if not runs:
        typer.echo("No runs yet.")
    for r in runs:
        typer.echo(_run_line(r))


def _run_line(r: dict) -> str:
    status = "pass" if r["passed"] else "fail"
    if r["finished"] == 0:
        status += " (not finished)"
    if r["invalid_tool_calls"]:
        status += f" invalid_tool_calls={r['invalid_tool_calls']}"
    scores = " ".join(f"{k}={v:g}" for k, v in r["scores"].items())
    cost = "?" if r["cost"] is None else f"${r['cost']:.4f}"
    attempt = f"#{r['attempt']}" if r["attempt"] is not None else ""
    return (
        f"{r['task']}/{r['language']}  {r['agent']}  {r['model']}{attempt}  {status}"
        f"  turns={r['turns']} tokens={r['tokens']} cost={cost}  {scores}".rstrip()
    )


@app.command("build-images")
def build_images_cmd(dockerfiles: Path = Path("docker")):
    """Build the task images (bloatbench-<name>) from docker/<name>.Dockerfile."""
    build_images(dockerfiles)


@app.command()
def version():
    """Print the BloatBench version."""
    typer.echo(pkg_version("bloatbench"))
