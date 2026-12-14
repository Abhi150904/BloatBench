import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bloatbench.adapters.command import CommandAgent
from bloatbench.tasks.loader import load_task, load_tasks

TASKS = Path(__file__).parent.parent / "tasks"


def test_load_example_task():
    task = load_task(TASKS / "email-validator" / "python")
    assert (task.id, task.type, task.language) == ("email-validator", "simple", "python")
    assert "is_valid_email" in task.prompt
    assert task.test_command == "python -m pytest -q -p no:cacheprovider"


def test_bad_task_yaml_is_rejected(tmp_path):
    (tmp_path / "task.yaml").write_text("id: x\ntype: simple\n")
    with pytest.raises(TypeError):
        load_task(tmp_path)


def run_hidden_tests(task, solution_dir: Path, tmp_path: Path) -> int:
    tmp_path.mkdir()
    for f in [*solution_dir.iterdir(), *(task.path / "tests").iterdir()]:
        shutil.copy(f, tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=tmp_path,
        capture_output=True,
    ).returncode


@pytest.mark.parametrize("task", load_tasks(TASKS), ids=lambda t: f"{t.id}-{t.language}")
def test_reference_passes_and_starter_fails(task, tmp_path):
    if task.language != "python":
        pytest.skip("only Python tasks run locally")
    assert run_hidden_tests(task, (task.path / task.reference).parent, tmp_path / "ref") == 0
    assert run_hidden_tests(task, task.path / "starter", tmp_path / "starter") != 0


def test_command_agent_runs_in_workdir_with_prompt(tmp_path):
    script = "import sys; open('out.txt', 'w').write(sys.argv[1])"
    agent = CommandAgent(f'"{sys.executable}" -c "{script}" {{prompt}}')
    agent.run(tmp_path, "it's a $prompt; with spaces")
    assert (tmp_path / "out.txt").read_text() == "it's a $prompt; with spaces"
