import contextlib
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from bloatbench.adapters.base import Agent, AgentResult
from bloatbench.tasks.loader import Task

TIMEOUT = 300  # seconds per container
# Output the docker client prints itself when it or the daemon fails, before any test runs.
DAEMON_ERRORS = (
    "docker:",
    "error during connect",
    "Error response from daemon",
    "failed to connect to the docker API",
)
GRACE = 30  # seconds the docker client gets beyond TIMEOUT, and `docker kill` gets in all
SKIP_DIRS = {".pytest_cache", "__pycache__", "node_modules", ".git"}  # tool output, not agent code


class DockerError(RuntimeError):
    """Docker itself failed or hung, so there is no result to judge the code by."""


@dataclass
class RunResult:
    passed: bool
    files: dict[str, str]  # the agent's final files, path -> text (hidden tests not included)
    agent: AgentResult
    test_output: str


def docker_run(
    image: str, workdir: Path, command: str, timeout: int = TIMEOUT
) -> subprocess.CompletedProcess:
    """Run `command` in a fresh container with `workdir` mounted at /work."""
    # `timeout` inside the container stops runaway code. The wait below is for a hung container
    # or daemon: the container is killed by name, then the docker client itself.
    # Output goes to a file, not a pipe: on Windows a pipe a child process still holds open
    # makes reading it wait forever, even after the timeout.
    # shortcut: container runs as root, so on Linux hosts files it writes are root-owned;
    # pass --user before running on Linux CI.
    name = f"bloatbench-{uuid.uuid4().hex}"
    args = (
        ["docker", "run", "--rm", "--name", name]
        + ["--network", "none", "--memory", "1g", "--cpus", "1"]
        # Files a container leaves behind can be undeletable from a Windows host.
        + ["-e", "PYTHONDONTWRITEBYTECODE=1"]
        + ["--mount", f"type=bind,src={workdir},dst=/work", "-w", "/work"]
        + [image, "timeout", str(timeout), "sh", "-c", command]
    )
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:
        client = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
        try:
            returncode = client.wait(timeout=timeout + GRACE)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(subprocess.TimeoutExpired):  # a hung daemon can't kill either
                kill = ["docker", "kill", name]
                subprocess.run(
                    kill, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=GRACE
                )
            client.kill()
            raise DockerError("container timed out") from None
        out.seek(0)
        output = out.read()
    # 125: docker could not start the container. A daemon error can exit 1, like failing tests.
    if returncode == 125 or output.startswith(DAEMON_ERRORS):
        raise DockerError(output.strip())
    return subprocess.CompletedProcess(args, returncode, output)


def check_docker() -> None:
    """Raise DockerError unless the Docker daemon answers within a few seconds."""
    try:
        # No pipes: a hung client could hold them open (see docker_run).
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if subprocess.run(["docker", "info"], timeout=20, **quiet).returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):  # OSError: no docker command at all
        pass
    raise DockerError("Docker is not running")


def build_images(dockerfiles: Path) -> None:
    """Build bloatbench-<name> from each <name>.Dockerfile."""
    for f in sorted(dockerfiles.glob("*.Dockerfile")):
        subprocess.run(
            ["docker", "build", "-t", f"bloatbench-{f.stem}", "-f", f, dockerfiles], check=True
        )


def read_files(folder: Path) -> dict[str, str]:
    """Text files under `folder`, as relative path -> text."""
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(folder).parts):
            try:
                files[p.relative_to(folder).as_posix()] = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                pass  # binary output (caches, builds) is not code the agent wrote
    return files


def is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def run_hidden_tests(
    task: Task, files: dict[str, str], timeout: int = TIMEOUT
) -> subprocess.CompletedProcess:
    """Run the hidden tests on `files`, without the agent's own tests: those must not decide."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for path, text in files.items():
            if not is_test_file(path):
                target = Path(tmp) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8", newline="\n")
        shutil.copytree(task.path / "tests", tmp, dirs_exist_ok=True)
        return docker_run(task.image, Path(tmp), task.test_command, timeout)


def run_task(task: Task, agent: Agent) -> RunResult:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "work"
        shutil.copytree(task.path / "starter", work)
        result = agent.run(work, task.prompt)
        files = read_files(work)
    # Hidden tests run in a separate folder, after the agent has exited, so it never sees them.
    print("running hidden tests", file=sys.stderr)
    proc = run_hidden_tests(task, files)
    return RunResult(proc.returncode == 0, files, result, proc.stdout)
