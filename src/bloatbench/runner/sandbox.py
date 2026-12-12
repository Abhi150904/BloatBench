import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from bloatbench.adapters.base import Agent, AgentResult
from bloatbench.tasks.loader import Task

TIMEOUT = 300  # seconds per container
SKIP_DIRS = {".pytest_cache", "__pycache__", "node_modules", ".git"}  # tool output, not agent code


@dataclass
class RunResult:
    passed: bool
    files: dict[str, str]  # the agent's final files, path -> text (hidden tests not included)
    agent: AgentResult
    test_output: str


def docker_run(image: str, workdir: Path, command: str) -> subprocess.CompletedProcess:
    """Run `command` in a fresh container with `workdir` mounted at /work."""
    # `timeout` inside the container stops runaway code; killing the docker client would not.
    # shortcut: container runs as root, so on Linux hosts files it writes are root-owned;
    # pass --user before running on Linux CI.
    return subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "1"]
        + ["--mount", f"type=bind,src={workdir},dst=/work", "-w", "/work"]
        + [image, "timeout", str(TIMEOUT), "sh", "-c", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def build_images(dockerfiles: Path) -> None:
    """Build bloatbench-<name> from each <name>.Dockerfile."""
    for f in sorted(dockerfiles.glob("*.Dockerfile")):
        subprocess.run(
            ["docker", "build", "-t", f"bloatbench-{f.stem}", "-f", f, dockerfiles], check=True
        )


def run_task(task: Task, agent: Agent) -> RunResult:
    with tempfile.TemporaryDirectory() as tmp:
        work, scoring = Path(tmp) / "work", Path(tmp) / "scoring"
        shutil.copytree(task.path / "starter", work)
        result = agent.run(work, task.prompt)

        files = {}
        for p in sorted(work.rglob("*")):
            if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(work).parts):
                try:
                    files[p.relative_to(work).as_posix()] = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    pass  # binary output (caches, builds) is not code the agent wrote

        # Tests go into a copy, after the agent has exited, so it never sees them.
        shutil.copytree(work, scoring)
        shutil.copytree(task.path / "tests", scoring, dirs_exist_ok=True)
        proc = docker_run(task.image, scoring, task.test_command)
    return RunResult(proc.returncode == 0, files, result, proc.stdout)
