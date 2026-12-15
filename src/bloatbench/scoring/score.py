from bloatbench.runner.sandbox import read_files, run_hidden_tests
from bloatbench.scoring.extras import extra_scores
from bloatbench.scoring.lines import line_scores
from bloatbench.scoring.removable import removable_scores
from bloatbench.tasks.loader import Task

RERUN_TIMEOUT = 30  # seconds; deleting a line like `i += 1` can leave an endless loop


def score(task: Task, files: dict[str, str]) -> tuple[dict[str, float], dict[str, list[int]]]:
    """Score the agent's final files. Only meaningful for a run that passed the hidden tests.

    Returns the named scores, and the removable line numbers per file.
    """
    starter = read_files(task.path / "starter")
    reference = read_files(task.path / "reference")
    written = {path: text for path, text in files.items() if text != starter.get(path)}

    def tests_pass(changed: dict[str, str]) -> bool:
        return run_hidden_tests(task, changed, RERUN_TIMEOUT).returncode == 0

    removable, removable_at = removable_scores(files, starter, tests_pass)
    scores = {
        **line_scores(written, reference, starter),
        **extra_scores(files, {**starter, **reference}),
        **removable,
    }
    return scores, removable_at
