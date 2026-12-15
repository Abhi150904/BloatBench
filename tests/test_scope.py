import json
import subprocess
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from bloatbench import cli, config
from bloatbench.adapters.base import AgentResult
from bloatbench.cache import Cache
from bloatbench.cli import app
from bloatbench.runner.sandbox import RunResult
from bloatbench.scoring import scope
from bloatbench.scoring.scope import numbered_diff, scope_check

STARTER = {"even.py": "def is_even(n):\n    raise NotImplementedError\n"}
AGENT = {
    "even.py": "import logging\n\n\ndef is_even(n):\n    logging.info(n)\n    return n % 2 == 0\n",
    "test_even.py": "assert True\n",  # the agent's own test: not shown to the judge
}
FEATURES = {
    "features": [
        {"name": "parity", "file": "even.py", "lines": [[4, 4], [6, 6]], "requested": True},
        {"name": "logging", "file": "even.py", "lines": [[1, 3], [5, 5]], "requested": False},
    ]
}
JUDGE = ("vercel", "judge-model")


class FakeSDK:
    """Stands in for openai.OpenAI: replies with `replies` in order and records requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        message = {"role": "assistant", "content": self.replies.pop(0)}
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1200}
        reply = {"choices": [{"message": message}], "usage": usage}
        return SimpleNamespace(model_dump=lambda mode: reply)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "test")
    return Cache(str(tmp_path / "db.sqlite"))


def check(cache, sdk, namespace="scope/even/python/1"):
    return scope_check(cache, JUDGE, namespace, "Write is_even.", STARTER, AGENT, sdk)


def test_diff_is_numbered_like_the_agent_file():
    diff, added = numbered_diff(STARTER, AGENT)
    assert "test_even.py" not in diff and added == {"even.py": {1, 5, 6}}  # blank lines skipped
    assert "   5 +     logging.info(n)" in diff and "   4   def is_even(n):" in diff
    assert "     -     raise NotImplementedError" in diff


def test_valid_reply(cache):
    sdk = FakeSDK("```json\n" + json.dumps(FEATURES) + "\n```")
    scores, unrequested = check(cache, sdk)
    assert scores == {"unrequested_features": 1, "unrequested_lines": 2}  # no price: no cost
    assert unrequested == {"even.py": [1, 5]}
    [request] = sdk.requests
    assert request["model"] == "judge-model" and "logging.info(n)" in str(request["messages"])
    assert request["response_format"] == {"type": "json_object"}
    assert (request["max_tokens"], request["reasoning_effort"]) == (4000, "low")


def test_judge_gets_a_short_timeout_and_few_retries(cache, monkeypatch, capsys):
    made = {}

    def make_sdk(provider, **kwargs):
        made.update(kwargs, provider=provider)
        return FakeSDK(json.dumps(FEATURES))

    monkeypatch.setattr(scope, "make_sdk", make_sdk)
    check(cache, None)
    assert made == {"provider": "vercel", "timeout": 120, "max_retries": 2}
    assert capsys.readouterr().err.splitlines() == [
        "scope check: asking vercel judge-model",
        "scope check: done",
    ]


def test_unrequested_lines_are_logical_lines(cache):
    agent = {"even.py": "def is_even(n):\n    print(\n        n,\n    )\n    return n % 2 == 0\n"}
    features = [{"name": "print", "file": "even.py", "lines": [[2, 4]], "requested": False}]
    sdk = FakeSDK(json.dumps({"features": features}))
    scores, unrequested = scope_check(cache, JUDGE, "ns", "Write is_even.", STARTER, agent, sdk)
    assert scores["unrequested_lines"] == 1 and unrequested == {"even.py": [2, 3, 4]}


def test_invalid_reply_is_retried_and_both_calls_are_paid(cache, monkeypatch):
    monkeypatch.setitem(config.PRICES, JUDGE, (1.0, 10.0))  # $ per 1M tokens
    bad_file = {"features": [{**FEATURES["features"][0], "file": "nope.py"}]}
    sdk = FakeSDK(json.dumps(bad_file), json.dumps(FEATURES))
    scores = check(cache, sdk)[0]
    assert scores["unrequested_lines"] == 2
    # Per call: 1000 input tokens, 200 billed as output (100 visible + 100 thinking).
    assert scores["judge_cost"] == pytest.approx(2 * (1000 * 1.0 + 200 * 10.0) / 1e6)
    retry = sdk.requests[1]["messages"][-1]["content"]
    assert "'nope.py' is not a file in the diff" in retry and "JSON object only" in retry


def test_reply_still_invalid_skips_the_check(cache, capsys):
    sdk = FakeSDK("Sure! Here are the features:", '{"features": [{"name": "x"}]}')
    assert check(cache, sdk) == ({}, {})
    assert "not valid JSON, twice" in capsys.readouterr().err and len(sdk.requests) == 2


def test_no_key_skips_the_check(cache, monkeypatch, capsys):
    monkeypatch.delenv("AI_GATEWAY_API_KEY")
    sdk = FakeSDK()
    assert check(cache, sdk) == ({}, {}) and sdk.requests == []
    assert "AI_GATEWAY_API_KEY is not set" in capsys.readouterr().err


runner = CliRunner()


def test_rescore_reuses_the_cached_judge_call(cache, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setitem(config.PRICES, ("vercel", "judge-model"), (1.0, 10.0))
    run_id = cache.add_run("email-validator", "python", "bloatbench", "m", 1, 1, 0.5, True)
    cache.add_files(
        run_id, {"email_validator.py": "import logging\n\ndef is_valid_email(a): ...\n"}
    )
    features = [
        {"name": "log", "file": "email_validator.py", "lines": [[1, 1]], "requested": False}
    ]
    sdk = FakeSDK(json.dumps({"features": features}))  # one reply only: a second call would fail
    monkeypatch.setattr(scope, "make_sdk", lambda provider, **kwargs: sdk)
    monkeypatch.setattr(cli, "run_hidden_tests", lambda t, f: subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(cli, "score", lambda task, files: ({"line_ratio": 2}, {}))
    for _ in range(2):
        result = runner.invoke(app, ["rescore", "--judge-model", "judge-model"])
        assert result.exit_code == 0, result.output
    assert len(sdk.requests) == 1
    assert cache.runs()[0]["scores"] == {
        "line_ratio": 2,
        "unrequested_features": 1,
        "unrequested_lines": 1,
        "judge_cost": pytest.approx(0.003),
    }
    # The judge's $0.003 is added to the agent's $0.50 once, however often the run is rescored.
    assert "$0.5030" in result.output and "$0.5030" in runner.invoke(app, ["report"]).output
    assert cache.marked_lines(run_id, "unrequested") == {"email_validator.py": [1]}
    shown = runner.invoke(app, ["show", str(run_id)], env={"COLUMNS": "200"}).output
    assert " ? import logging" in shown


def test_run_without_judge_key_still_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("OPENAI_API_KEY", "test")  # the agent's key; the judge has none
    files = {"email_validator.py": "def is_valid_email(a): ..."}
    result = RunResult(True, files, AgentResult(2, 500, finished=True), "1 passed")
    monkeypatch.setattr(cli, "run_task", lambda task, agent: result)
    monkeypatch.setattr(cli, "score", lambda task, files: ({"line_ratio": 2}, {}))
    output = runner.invoke(app, ["run", "tasks/email-validator/python", "--model", "m"]).output
    assert "AI_GATEWAY_API_KEY is not set" in output
    [run] = Cache(config.DB_PATH).runs()
    assert run["passed"] and run["scores"] == {"line_ratio": 2}


def test_unknown_judge_provider_is_rejected():
    result = runner.invoke(app, ["rescore", "--judge-provider", "nope"])
    assert result.exit_code != 0 and "unknown provider 'nope'" in result.output
