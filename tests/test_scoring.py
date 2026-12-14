import subprocess
from pathlib import Path

import pytest

from bloatbench.parsing.parser import captures
from bloatbench.runner.sandbox import read_files
from bloatbench.scoring import removable
from bloatbench.scoring import score as score_module
from bloatbench.scoring.extras import extra_scores
from bloatbench.scoring.lines import code_lines, line_scores
from bloatbench.scoring.removable import removable_scores
from bloatbench.tasks.loader import load_task

FIXTURES = Path(__file__).parent / "fixtures"
STARTER, REFERENCE, AGENT = (read_files(FIXTURES / d) for d in ("starter", "reference", "agent"))
TASK = load_task(Path(__file__).parent.parent / "tasks" / "email-validator" / "python")


class FakeTests:
    """Fake test runner: executes even.py in memory instead of in Docker."""

    def __init__(self):
        self.runs = 0

    def __call__(self, files):
        self.runs += 1
        module = {"__name__": "even"}
        try:
            exec(files["even.py"], module)
            return module["is_even"](2) and not module["is_even"](3)
        except Exception:
            return False


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("", 0),
        ("# comment\n\n'''docstring'''\n", 0),
        ("x = [\n    1,\n    2,\n]\n", 1),  # wrapped statement
        ("def f():\n    '''doc'''\n    # why\n    return 1  # one\n", 2),
        ("@cache\ndef f():\n    if x:\n        return 1\n    else:\n        return 2\n", 6),
        ("class A:\n    '''doc'''\n    x = 'not a docstring'\n", 2),
    ],
)
def test_code_lines(source, lines):
    assert len(code_lines(source)) == lines


def test_line_scores_ignore_other_file_types():
    agent = {**AGENT, "README.md": "# Even\n"}
    expected = {"agent_lines": 10, "reference_lines": 2, "line_ratio": 5.0}
    assert line_scores(agent, REFERENCE) == expected


def test_extra_scores():
    helpers = "import os.path\nimport even\nfrom . import even\nclass EvenError: ...\n"
    assert extra_scores({**AGENT, "pkg/helpers.py": helpers}, {**STARTER, **REFERENCE}) == {
        "new_files": 1,
        "new_stdlib_imports": 2,  # logging, os; the project's own modules don't count
        "new_third_party_imports": 1,  # yaml
        "new_classes": 2,
    }


def test_removable_finds_everything_but_the_needed_function():
    tests = FakeTests()
    assert removable_scores(AGENT, STARTER, tests) == {
        # Includes `import logging` and EvenError, which only other unused code needs.
        "removable_lines": 8,
        "removable_share": 0.8,
        "unchecked_blocks": 0,
    }
    assert tests.runs == 8  # 7 blocks, then the return inside is_even; no docstrings


def test_removable_skips_starter_code_and_agent_tests():
    tests = FakeTests()
    files = {**REFERENCE, "test_even.py": "def test_it(): ...\n", "util.py": "X = 1\n"}
    starter = {**STARTER, "util.py": "X = 1\n"}
    assert removable_scores(files, starter, tests)["removable_lines"] == 0
    assert tests.runs == 2  # only is_even and its return


def test_removable_stops_at_the_cap(monkeypatch):
    monkeypatch.setattr(removable, "MAX_TEST_RUNS", 3)
    tests = FakeTests()
    scores = removable_scores(AGENT, STARTER, tests)
    assert tests.runs == 3
    # Checked: load, StrictEvenError (4 removable lines) and is_even, but not its return.
    assert scores["unchecked_blocks"] == 5 and scores["removable_share"] == pytest.approx(4 / 5)


def test_removable_looks_inside_needed_functions():
    source = """\
def is_even(n):
    if n is None:
        return False
    if n % 2 == 0:
        log = []
        return True
    else:
        return False
"""
    scores = removable_scores({"even.py": source}, STARTER, FakeTests())
    # Removed: the None check (2 lines), `log = []`, and `return False` (None is falsy too).
    assert scores["removable_lines"] == 4 and scores["removable_share"] == 0.5


def test_deleting_the_only_statement_leaves_valid_code():
    source = "def unused():\n    x = 'é'\n"
    [block] = captures(source, "block")
    [statement] = removable._inner_statements(block)
    without = removable._without(source.encode(), statement)
    compile(without, "x.py", "exec")
    assert len(without) == len(source.encode()) and b"x =" not in without


def test_reference_scores_as_bloat_free(monkeypatch):
    failed = subprocess.CompletedProcess([], 1, "")  # no block can be removed
    monkeypatch.setattr(score_module, "run_hidden_tests", lambda task, files, timeout: failed)
    scores = score_module.score(TASK, read_files(TASK.path / "reference"))
    assert scores == {
        "agent_lines": 6,
        "reference_lines": 6,
        "line_ratio": 1.0,
        "new_files": 0,
        "new_stdlib_imports": 0,
        "new_third_party_imports": 0,
        "new_classes": 0,
        "removable_lines": 0,
        "removable_share": 0.0,
        "unchecked_blocks": 0,
    }
