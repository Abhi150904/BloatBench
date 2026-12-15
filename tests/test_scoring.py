import subprocess
from pathlib import Path

import pytest

from bloatbench.parsing.parser import captures
from bloatbench.runner.sandbox import read_files
from bloatbench.scoring import removable
from bloatbench.scoring import score as score_module
from bloatbench.scoring.extras import extra_scores
from bloatbench.scoring.lines import (
    changed_code_lines,
    changed_doc_lines,
    code_lines,
    line_scores,
)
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


def test_changed_code_lines():
    old = "def f(a):\n    return g(\n        a,\n    )\n"
    new = "def f(a):\n    return g(\n        a + 1,\n    )\n\n\ndef h():\n    pass\n"
    changed = changed_code_lines(old, new)
    # The wrapped return (changed on its 2nd row) counts once; the unchanged `def f` not at all.
    assert sorted(map(sorted, changed.values())) == [[2, 3, 4], [7], [8]]


def test_line_scores_count_only_what_changed_since_the_starter():
    agent = {**AGENT, "README.md": "# Even\n"}
    assert line_scores(agent, REFERENCE, STARTER) == {
        "agent_lines": 10,
        "reference_lines": 1,  # `def is_even` is the starter's
        "line_ratio": 10.0,
        "doc_lines": 4,  # 2 docstrings, 1 comment, 1 class docstring
        "reference_doc_lines": 0,
    }


def test_changed_doc_lines():
    old = 'def f():\n    """Kept."""\n    return 1\n'
    new = (
        'def f():\n    """Kept."""\n    # why\n    return 2  # trailing\n\n\n'
        'def g():\n    """Two\n\n    lines."""\n    x = "# not a comment"\n'
    )
    # The unchanged docstring, the blank row inside the new one and the string don't count.
    assert changed_doc_lines(old, new) == {3, 4, 8, 10}
    assert changed_doc_lines("", "# only\n") == {1}


def test_line_ratio_ignores_the_helper_in_the_starter():
    task = Path(__file__).parent.parent / "tasks" / "total-duration" / "python"
    starter, reference = read_files(task / "starter"), read_files(task / "reference")
    body = """    if not isinstance(durations, list):
        raise TypeError("durations must be a list")
    total = 0
    for text in durations:
        if not isinstance(text, str):
            raise TypeError("each duration must be a string")
        seconds = parse_duration(text)
        total += seconds
    return total
"""
    agent = {
        "durations.py": starter["durations.py"].replace("    raise NotImplementedError\n", body)
    }
    scores = line_scores(agent, reference, starter)
    assert (scores["agent_lines"], scores["reference_lines"]) == (9, 1)  # 9x, not (9+6)/(1+6)


def test_extra_scores():
    helpers = "import os.path\nimport even\nfrom . import even\nclass EvenError: ...\n"
    tests = {"test_even.py": "", "tests/conftest.py": ""}
    agent = {**AGENT, **tests, "pkg/helpers.py": helpers}
    assert extra_scores(agent, {**STARTER, **REFERENCE}) == {
        "new_files": 1,
        "new_test_files": 2,
        "new_stdlib_imports": 2,  # logging, os; the project's own modules don't count
        "new_third_party_imports": 1,  # yaml
        "new_classes": 2,
    }


def test_removable_finds_everything_but_the_needed_function():
    tests = FakeTests()
    scores, removable_at = removable_scores(AGENT, STARTER, tests)
    assert scores == {
        # Includes `import logging` and EvenError, which only other unused code needs.
        "removable_lines": 8,
        "removable_share": 0.8,
        "unchecked_blocks": 0,
    }
    removed = {AGENT["even.py"].split("\n")[n - 1] for n in removable_at["even.py"]}
    assert "import logging" in removed and "    return yaml.safe_load(text)" in removed
    assert "def is_even(" not in removed and "    return n % 2 == 0" not in removed
    assert tests.runs == 8  # 7 blocks, then the return inside is_even; no docstrings


def test_removable_skips_starter_code_and_agent_tests():
    tests = FakeTests()
    files = {**REFERENCE, "test_even.py": "def test_it(): ...\n", "util.py": "X = 1\n"}
    starter = {**STARTER, "util.py": "X = 1\n"}
    assert removable_scores(files, starter, tests)[0]["removable_lines"] == 0
    assert tests.runs == 2  # only is_even and its return


def test_removable_stops_at_the_cap(monkeypatch):
    monkeypatch.setattr(removable, "MAX_TEST_RUNS", 3)
    tests = FakeTests()
    scores, _ = removable_scores(AGENT, STARTER, tests)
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
    scores, removable_at = removable_scores({"even.py": source}, STARTER, FakeTests())
    # Removed: the None check (2 lines), `log = []`, and `return False` (None is falsy too).
    assert scores["removable_lines"] == 4 and scores["removable_share"] == 0.5
    assert sorted(removable_at["even.py"]) == [2, 3, 5, 8]


class RecordingTests(FakeTests):
    """FakeTests that also checks every version it runs is valid Python."""

    def __call__(self, files):
        compile(files["even.py"], "even.py", "exec")
        return super().__call__(files)


NEEDLESS_TRY = """\
def is_even(n):
    try:
        return n % 2 == 0
    except TypeError:
        return False
"""


def test_needless_try_except_is_unwrapped():
    tests = RecordingTests()
    scores, removable_at = removable_scores({"even.py": NEEDLESS_TRY}, STARTER, tests)
    # The try, the except and its return go; the try body stays (and is still needed).
    assert scores["removable_lines"] == 3 and scores["removable_share"] == 3 / 5
    assert sorted(removable_at["even.py"]) == [2, 4, 5]
    assert tests.runs == 4  # the function, the try, the try unwrapped, the kept return


def test_if_else_is_unwrapped_to_the_needed_branch():
    source = """\
def is_even(n):
    if isinstance(n, bool):
        return n is False
    else:
        return n % 2 == 0
"""
    tests = RecordingTests()
    scores, removable_at = removable_scores({"even.py": source}, STARTER, tests)
    # Only the else branch is needed: the if, its body and `else:` go.
    assert scores["removable_lines"] == 3 and sorted(removable_at["even.py"]) == [2, 3, 4]
    assert tests.runs == 5  # function, if, if-branch only (fails), else-branch only, its return


def test_unwrapping_counts_toward_the_cap(monkeypatch):
    monkeypatch.setattr(removable, "MAX_TEST_RUNS", 2)
    tests = FakeTests()
    scores, _ = removable_scores({"even.py": NEEDLESS_TRY}, STARTER, tests)
    assert tests.runs == 2 and scores["removable_lines"] == 0  # no run left to unwrap the try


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
    scores, removable_at = score_module.score(TASK, read_files(TASK.path / "reference"))
    assert removable_at == {}
    assert scores == {
        "agent_lines": 5,
        "reference_lines": 5,
        "line_ratio": 1.0,
        "doc_lines": 0,
        "reference_doc_lines": 0,
        "new_files": 0,
        "new_test_files": 0,
        "new_stdlib_imports": 0,
        "new_third_party_imports": 0,
        "new_classes": 0,
        "removable_lines": 0,
        "removable_share": 0.0,
        "unchecked_blocks": 0,
    }
