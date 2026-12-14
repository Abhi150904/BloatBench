import httpx2
import openai
import pytest
from typer.testing import CliRunner

from bloatbench import cli, config
from bloatbench.adapters.base import AgentResult
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.cli import app
from bloatbench.runner.sandbox import DockerError, RunResult

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0 and result.output.strip() == "0.1.0"


def test_report(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    assert "No runs yet." in runner.invoke(app, ["report"]).output

    cache = Cache(db)
    cache.add_scores(
        cache.add_run("email-validator", "python", "fake", "m", 2, 10, 0, True), {"bloat": 5}
    )
    out = runner.invoke(app, ["report"]).output
    assert "email-validator/python" in out and "pass" in out and "bloat=5" in out


def test_run_logs_the_run(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # client is built but never called
    ran = []

    def fake_run_task(task, agent):
        ran.append((task.id, agent))
        return RunResult(
            False, {}, AgentResult(8, 900, finished=False, invalid_tool_calls=3), "1 failed"
        )

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])

    assert result.exit_code == 0, result.output
    assert "fail" in result.output and "1 failed" in result.output
    assert "fail (not finished) invalid_tool_calls=3  turns=8 tokens=900 cost=?" in result.output
    assert isinstance(ran[0][1], ModelAgent) and ran[0][1].client.namespace.endswith("/m/1")
    [run] = Cache(db).runs()
    keys = ("agent", "model", "turns", "tokens", "passed", "finished", "invalid_tool_calls")
    assert tuple(run[k] for k in keys) == ("bloatbench", "m", 8, 900, 0, 0, 3)
    assert run["cost"] is None and run["scores"] == {}  # unknown price; failed runs aren't scored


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
    monkeypatch.setattr(cli, "score", lambda task, files: {"line_ratio": 2.5})
    args = ["run", "tasks/email-validator/python", "--model", "m"]
    assert "line_ratio=2.5" in runner.invoke(app, args).output
    assert "line_ratio=2.5" in runner.invoke(app, ["report"]).output
    again = runner.invoke(app, args)
    assert again.exit_code == 0
    assert "Attempt 1 is already logged" in again.output and "m#1  pass" in again.output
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
