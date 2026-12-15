import subprocess

import httpx2
import openai
import pytest
from typer.testing import CliRunner

from bloatbench import cli, config
from bloatbench.adapters.base import AgentResult
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.cli import app
from bloatbench.providers.client import run_namespace
from bloatbench.runner.sandbox import DockerError, RunResult
from bloatbench.tasks.loader import load_tasks

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0 and result.output.strip() == "0.1.0"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    return Cache(db)


AGENT_FILES = {
    "email_validator.py": "import os  # dots‑and [brackets]\n\n\ndef is_valid_email(a): ...\n",
    "extra.py": "X = 1\n",
}


def log_run(cache, model, passed=True, files=AGENT_FILES, **kwargs):
    run_id = cache.add_run(
        "email-validator", "python", "bloatbench", model, 8, 900, None, passed, **kwargs
    )
    cache.add_files(run_id, files)
    return run_id


def test_report_is_a_table(cache):
    assert "No runs yet." in runner.invoke(app, ["report"]).output
    run_id = log_run(cache, "a/long-model", finished=False, invalid_tool_calls=2, attempt=3)
    scores = {"line_ratio": 5.5, "removable_share": 0.364, "doc_lines": 12, "new_files": 1}
    cache.set_scores(run_id, scores, {})
    cache.add_run("email-validator", "python", "bloatbench", "m", 2, 10, 0, False)

    header, first, second = runner.invoke(app, ["report"]).output.splitlines()
    assert (
        header.split()
        == (
            "id task model attempt pass turns tokens cost line_ratio removable% doc_lines"
            " invalid_calls"
        ).split()
    )
    assert first.split() == (
        "1 email-validator/python a/long-model 3 yes (unfinished) 8 900 ? 5.50 36% 12 2".split()
    )
    assert second.split() == "2 email-validator/python m - no 2 10 $0.0000 - - - 0".split()
    assert header.index("line_ratio") == first.index("5.50") == second.index("-  ", 60)


def test_show_marks_removable_lines_next_to_the_reference(cache):
    run_id = log_run(cache, "m")
    cache.set_scores(run_id, {"line_ratio": 5.5, "new_files": 1}, {"email_validator.py": [1]})
    result = runner.invoke(app, ["show", str(run_id)], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "line_ratio              5.5" in result.output and "extra.py" in result.output
    [first] = [line for line in result.output.splitlines() if "import os" in line]
    assert first.split()[:3] == ["-", "import", "os"] and "[brackets]" in first
    assert first.split()[-2:] == ["import", "re"]  # the reference's first line, on the same row
    [needed] = [line for line in result.output.splitlines() if "is_valid_email(a)" in line]
    assert not needed.strip().startswith("-")


def test_show_never_cuts_off_code(cache):
    run_id = log_run(cache, "m", files={"email_validator.py": "x = '" + "y" * 200 + "'\n"})
    output = runner.invoke(app, ["show", str(run_id)], env={"COLUMNS": "80"}).output
    assert output.count("y") >= 200 and "…" not in output


def test_show_without_files_or_run(cache):
    run_id = log_run(cache, "m", files={})
    assert "before files were saved" in runner.invoke(app, ["show", str(run_id)]).output
    missing = runner.invoke(app, ["show", "99"])
    assert missing.exit_code != 0 and "no run 99" in missing.output


def test_rescore_retests_runs_with_files(cache, monkeypatch):
    good, outdated = log_run(cache, "good"), log_run(cache, "outdated", files={"bad.py": ""})
    old = log_run(cache, "old", files={})
    fixed = log_run(cache, "fixed", passed=False, test_output="1 failed")
    broken = log_run(cache, "broken", passed=False, files={"bad.py": ""}, test_output="old")
    for run_id in (good, outdated, old):
        cache.set_scores(run_id, {"line_ratio": 1}, {})

    def hidden_tests(task, files):  # they changed since these runs were logged
        bad = "bad.py" in files
        return subprocess.CompletedProcess([], int(bad), "1 failed" if bad else "9 passed")

    monkeypatch.setattr(cli, "run_hidden_tests", hidden_tests)
    monkeypatch.setattr(cli, "score", lambda task, files: ({"line_ratio": 2}, {"extra.py": [1]}))
    result = runner.invoke(app, ["rescore"])
    assert result.exit_code == 0 and "Run 2 fails the current hidden tests" in result.output
    assert f"Run {fixed} now passes the hidden tests: marked passed." in result.output
    assert f"Run {broken} now" not in result.output
    runs = {r["id"]: r for r in cache.runs()}
    assert {i: r["scores"].get("line_ratio") for i, r in runs.items()} == {
        good: 2,
        outdated: 1,  # a pass that now fails keeps its scores
        old: 1,  # no saved files: not tested
        fixed: 2,
        broken: None,
    }
    assert runs[fixed]["passed"] and runs[fixed]["test_output"] == "9 passed"
    assert not runs[broken]["passed"] and runs[broken]["test_output"] == "1 failed"
    assert cache.marked_lines(good, "removable") == {"extra.py": [1]}


def test_show_prints_the_test_output_of_a_failed_run(cache):
    failed = log_run(cache, "m", passed=False, test_output="E   assert False\n1 failed")
    passed = log_run(cache, "m2", test_output="9 passed")
    assert (
        "Hidden test output (end):\nE   assert False\n1 failed"
        in runner.invoke(app, ["show", str(failed)]).output
    )
    assert "Hidden test output" not in runner.invoke(app, ["show", str(passed)]).output


def test_run_and_run_all_stop_before_any_call_without_docker(cache, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def no_docker():
        raise DockerError("Docker is not running")

    def must_not_run(task, agent):
        raise AssertionError("the agent ran")

    monkeypatch.setattr(cli, "check_docker", no_docker)
    monkeypatch.setattr(cli, "run_task", must_not_run)
    for args in (["run", "tasks/slugify/python"], ["run-all", "--tasks", "slug*"]):
        result = runner.invoke(app, [*args, "--model", "m"])
        assert result.exit_code == 1 and "Docker is not running" in result.output
    assert cache.runs() == []


def test_rescore_stops_when_docker_fails(cache, monkeypatch):
    log_run(cache, "m")

    def fail(task, files):
        raise DockerError("daemon not running")

    monkeypatch.setattr(cli, "run_hidden_tests", fail)
    result = runner.invoke(app, ["rescore"])
    assert result.exit_code == 1 and "daemon not running" in result.output


def test_run_logs_the_run(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # client is built but never called
    ran = []

    def fake_run_task(task, agent):
        ran.append((task.id, agent))
        return RunResult(
            False,
            {"a.py": "x"},
            AgentResult(8, 900, finished=False, invalid_tool_calls=3),
            "1 failed",
        )

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])

    assert result.exit_code == 0, result.output
    assert "no (unfinished)" in result.output and "1 failed" in result.output
    assert isinstance(ran[0][1], ModelAgent) and ran[0][1].client.namespace.endswith("/m/1")
    [run] = Cache(db).runs()
    keys = ("agent", "model", "turns", "tokens", "passed", "finished", "invalid_tool_calls")
    assert tuple(run[k] for k in keys) == ("bloatbench", "m", 8, 900, 0, 0, 3)
    assert Cache(db).files(run["id"]) == {"a.py": "x"}
    assert run["cost"] is None and run["scores"] == {}  # unknown price; failed runs aren't scored
    assert run["test_output"] == "1 failed"  # saved for `bloatbench show`


def test_run_rejects_unknown_provider():
    result = runner.invoke(app, ["run", "tasks/x", "--model", "m", "--provider", "nope"])
    assert result.exit_code != 0 and "unknown provider" in result.output


def test_run_prints_api_error_in_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    body = '[{\n  "error": {"code": 400, "message": "Invalid JSON payload"}\n}]'
    response = httpx2.Response(400, text=body, request=httpx2.Request("POST", "http://x"))

    def fail(task, agent):
        raise openai.BadRequestError("Error code: 400", response=response, body=None)

    monkeypatch.setattr(cli, "run_task", fail)
    args = ["run", "tasks/email-validator/python", "--model", "gemini-x", "--provider", "gemini"]
    result = runner.invoke(app, args)

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)  # no traceback
    lines = result.output.strip().splitlines()
    assert lines == [
        'gemini gemini-x: HTTP 400: [{ "error": {"code": 400, "message": "Invalid JSON payload"} }]'
    ]


def test_same_attempt_twice_logs_one_row(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    ran = []

    def fake_run_task(task, agent):
        ran.append(task.id)
        return RunResult(True, {}, AgentResult(2, 500, finished=True), "1 passed")

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    monkeypatch.setattr(cli, "score", lambda task, files: ({"line_ratio": 2.5}, {}))
    args = ["run", "tasks/email-validator/python", "--model", "m"]
    assert "2.50" in runner.invoke(app, args).output
    again = runner.invoke(app, args)
    assert again.exit_code == 0
    assert "attempt 1 is already logged" in again.output and "2.50" in again.output
    assert len(ran) == 1 and len(Cache(db).runs()) == 1

    runner.invoke(app, [*args, "--attempt", "2"])
    assert [r["attempt"] for r in Cache(db).runs()] == [1, 2]


def test_docker_failure_logs_nothing(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def fail(task, agent):
        raise DockerError("daemon not running")

    monkeypatch.setattr(cli, "run_task", fail)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])
    assert result.exit_code == 1 and "Docker failed" in result.output
    assert Cache(db).runs() == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RuntimeError("boom"), "RuntimeError: boom"),
        (openai.APIConnectionError(request=httpx2.Request("POST", "http://x")), "Connection error"),
        (KeyboardInterrupt(), "Interrupted"),
    ],
)
def test_every_failure_prints_a_message(tmp_path, monkeypatch, error, message):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def fail(task, agent):
        raise error

    monkeypatch.setattr(cli, "run_task", fail)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])
    assert result.exit_code != 0 and message in result.output


def test_missing_key_and_missing_task_print_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])
    assert result.exit_code == 1 and "OPENAI_API_KEY" in result.output
    result = runner.invoke(app, ["run", "tasks/nope", "--model", "m"])
    assert result.exit_code == 1 and "No such file" in result.output


def test_rescore_prices_runs_from_saved_usage(cache, monkeypatch):
    free = log_run(cache, "free-model")  # logged as cost ? before its price existed
    unpriced, failed = log_run(cache, "unpriced"), log_run(cache, "paid", passed=False)
    cache.set_cost(unpriced, 0.25)  # a cost that can't be recomputed is kept
    no_calls = log_run(cache, "no-calls")
    cache.set_cost(no_calls, 0.5)
    for model, attempt in (("free-model", None), ("unpriced", None), ("paid", None)):
        ns = run_namespace("email-validator", "python", "bloatbench", model, attempt)
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1500}
        for call in range(2):
            cache.put_call(f"{ns}/{call}", ns, "groq", {}, {"usage": usage})
    cache.put_call("judge", "scope/email-validator/python/1", "groq", {}, {"usage": usage})
    monkeypatch.setitem(config.PRICES, ("groq", "free-model"), (0, 0))
    monkeypatch.setitem(config.PRICES, ("groq", "paid"), (1.0, 10.0))  # $ per 1M tokens
    failing = subprocess.CompletedProcess([], 1, "1 failed")
    monkeypatch.setattr(cli, "run_hidden_tests", lambda t, f: failing)

    assert runner.invoke(app, ["rescore"]).exit_code == 0
    costs = {r["id"]: r["cost"] for r in cache.runs()}
    # 2 calls of 1000 input + 500 output tokens; failed runs are priced too; the judge's call
    # (another namespace) is not the agent's.
    assert costs == {free: 0, unpriced: 0.25, failed: pytest.approx(0.012), no_calls: 0.5}


def test_run_all_skips_logged_keeps_going_and_reports(cache, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")  # clients are built, never called
    ids = [t.id for t in load_tasks(cli.TASKS)]
    already = cache.add_run("slugify", "python", "bloatbench", "m", 3, 30, 0, True, attempt=1)
    ran = []

    def fake_run_task(task, agent):
        ran.append(task.id)
        if task.id == "retry":
            raise RuntimeError("agent crashed")
        passed = task.id != "paginate"
        return RunResult(passed, {"a.py": "x"}, AgentResult(2, 100, 0.0, True), "1 failed")

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    monkeypatch.setattr(cli, "score", lambda task, files: ({"line_ratio": 2}, {}))
    result = runner.invoke(app, ["run-all", "--provider", "groq", "--model", "m"])

    assert ran == [i for i in ids if i != "slugify"]  # every task in order, the logged one skipped
    assert result.exit_code == 1
    assert "retry: Run failed:" in result.output and "RuntimeError: agent crashed" in result.output
    assert "1 of 10 tasks stopped with an error." in result.output
    table = result.output[result.output.index("id  task") :].splitlines()
    rows = [row.split() for row in table if "/python " in row]  # stderr lines are mixed in
    assert [row[1] for row in rows] == [f"{i}/python" for i in ids if i != "retry"]
    assert [row[0] for row in rows if row[1] == "slugify/python"] == [str(already)]  # not rerun
    logged = {r["task"]: r for r in cache.runs()}
    assert len(logged) == 9 and not logged["paginate"]["passed"] and "retry" not in logged


def test_run_all_pattern(cache, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    ran = []
    result = RunResult(True, {}, AgentResult(1, 10, 0.0, True), "")
    monkeypatch.setattr(cli, "run_task", lambda task, agent: ran.append(task.id) or result)
    monkeypatch.setattr(cli, "score", lambda task, files: ({}, {}))
    args = ["run-all", "--model", "m", "--attempt", "2", "--tasks", "*slug*"]
    assert runner.invoke(app, args).exit_code == 0
    assert ran == ["slugify", "unique-slugs"]
    assert {r["attempt"] for r in cache.runs()} == {2}
    nothing = runner.invoke(app, ["run-all", "--model", "m", "--tasks", "nope*"])
    assert nothing.exit_code != 0 and "no task id matches 'nope*'" in nothing.output
