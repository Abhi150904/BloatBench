import httpx2
import openai
from typer.testing import CliRunner

from bloatbench import cli, config
from bloatbench.adapters.base import AgentResult
from bloatbench.adapters.model import ModelAgent
from bloatbench.cache import Cache
from bloatbench.cli import app
from bloatbench.runner.sandbox import RunResult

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
        return RunResult(False, {}, AgentResult(turns=8, tokens=900, finished=False), "1 failed")

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"])

    assert result.exit_code == 0, result.output
    assert "fail" in result.output and "1 failed" in result.output
    assert "turns=8  (hit turn limit)" in result.output
    assert isinstance(ran[0][1], ModelAgent) and ran[0][1].client.namespace.endswith("/m/1")
    [run] = Cache(db).runs()
    logged = tuple(run[k] for k in ("agent", "model", "turns", "tokens", "passed", "finished"))
    assert logged == ("bloatbench", "m", 8, 900, 0, 0)
    assert "fail (hit turn limit)" in runner.invoke(app, ["report"]).output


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
