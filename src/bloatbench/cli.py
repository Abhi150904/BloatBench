from importlib.metadata import version as pkg_version
from pathlib import Path

import typer

from bloatbench import config
from bloatbench.cache import Cache
from bloatbench.tasks.loader import load_task

app = typer.Typer(no_args_is_help=True)


@app.command()
def run(task_dir: Path, agent: str = typer.Option(..., help="e.g. 'aider --message {prompt}'")):
    """Run an agent on one task and score it."""
    task = load_task(task_dir)
    typer.echo(f"Loaded {task.id} ({task.language}). The sandbox runner is not built yet.")
    raise typer.Exit(1)


@app.command()
def report():
    """Show logged runs and their scores."""
    runs = Cache(config.DB_PATH).runs()
    if not runs:
        typer.echo("No runs yet.")
    for r in runs:
        status = "pass" if r["passed"] else "fail"
        scores = " ".join(f"{k}={v:g}" for k, v in r["scores"].items())
        typer.echo(
            f"{r['task']}/{r['language']}  {r['agent']}  {r['model']}  {status}"
            f"  turns={r['turns']} tokens={r['tokens']} cost=${r['cost']:.4f}  {scores}".rstrip()
        )


@app.command()
def version():
    """Print the BloatBench version."""
    typer.echo(pkg_version("bloatbench"))
