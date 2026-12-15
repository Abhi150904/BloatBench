import sqlite3
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest  # openai>=3 ships httpx2

from bloatbench.cache import Cache
from bloatbench.providers.client import Client, make_sdk, run_namespace

NS = run_namespace("email-validator", "python", "model", "m", 1)

COMPLETION = {
    "id": "c1",
    "object": "chat.completion",
    "created": 0,
    "model": "fake",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hi"},
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}


class FakeSDK:
    """Stands in for openai.OpenAI; counts calls."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.calls += 1
        return SimpleNamespace(model_dump=lambda mode: COMPLETION)


def conversation(system, tool_output):
    opening = [{"role": "system", "content": system}, {"role": "user", "content": "task"}]
    return [opening, [*opening, {"role": "tool", "tool_call_id": "c", "content": tool_output}]]


def test_resumed_attempt_replays_by_turn_even_if_tool_output_changed(tmp_path):
    path = str(tmp_path / "db.sqlite")

    def attempt(system, tool_output):
        sdk = FakeSDK()
        client = Client("openai", Cache(path), NS, sdk=sdk)
        for messages in conversation(system, tool_output):
            assert client.chat(model="m", messages=messages) == COMPLETION
        return sdk.calls

    assert attempt("sys", "1 passed in 0.28s") == 2
    assert attempt("sys", "1 passed in 0.31s") == 0  # pytest timing changed; still replayed
    assert attempt("new sys", "1 passed in 0.28s") == 2  # prompt changed: no stale replies


def test_request_options_are_part_of_the_cache_key(tmp_path):
    cache, sdk = Cache(str(tmp_path / "db.sqlite")), FakeSDK()
    request = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    for options in ({}, {"reasoning_effort": "none"}, {"reasoning_effort": "none"}):
        Client("openai", cache, "ns", sdk).chat(**request, **options)
    assert sdk.calls == 2  # the option changed the request once; the repeat was replayed


def test_cache_survives_reopen(tmp_path):
    path = str(tmp_path / "db.sqlite")
    Client("openai", Cache(path), NS, sdk=FakeSDK()).chat(model="m", messages=[])
    sdk = FakeSDK()
    Client("openai", Cache(path), NS, sdk=sdk).chat(model="m", messages=[])
    assert sdk.calls == 0


def test_new_attempt_calls_fresh_but_resumed_attempt_reuses(tmp_path):
    path = str(tmp_path / "db.sqlite")
    attempt = {a: run_namespace("email-validator", "python", "model", "m", a) for a in (1, 2)}
    sdk = FakeSDK()
    Client("openai", Cache(path), attempt[1], sdk=sdk).chat(model="m", messages=[])
    Client("openai", Cache(path), attempt[2], sdk=sdk).chat(model="m", messages=[])
    assert sdk.calls == 2  # attempt 2 did not reuse attempt 1's answer

    resumed = FakeSDK()
    for a in (1, 2):
        Client("openai", Cache(path), attempt[a], sdk=resumed).chat(model="m", messages=[])
    assert resumed.calls == 0  # each resumed attempt replays its own answer


def test_failed_call_does_not_shift_replay_order(tmp_path):
    path = str(tmp_path / "db.sqlite")

    def answer(text):
        return {
            **COMPLETION,
            "choices": [{**COMPLETION["choices"][0], "message": {"content": text}}],
        }

    replies = [answer("first"), RuntimeError("HTTP 400"), answer("second")]

    def create(**request):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(model_dump=lambda mode: reply)

    sdk = FakeSDK()
    sdk.chat.completions.create = create
    client = Client("openai", Cache(path), NS, sdk=sdk)
    client.chat(model="m", messages=[])
    with pytest.raises(RuntimeError):
        client.chat(model="m", messages=[])
    client.chat(model="m", messages=[])  # the retry, cached as call 1

    resumed_sdk = FakeSDK()
    resumed = Client("openai", Cache(path), NS, sdk=resumed_sdk)
    contents = [resumed.chat(model="m", messages=[])["choices"][0]["message"]["content"]]
    contents.append(resumed.chat(model="m", messages=[])["choices"][0]["message"]["content"])
    assert contents == ["first", "second"] and resumed_sdk.calls == 0


def test_token_usage_is_stored(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    Client("openai", cache, NS, sdk=FakeSDK()).chat(model="m", messages=[])
    row = cache.db.execute(
        "SELECT namespace, prompt_tokens, completion_tokens, total_tokens FROM api_calls"
    ).fetchone()
    assert tuple(row) == (NS, 12, 3, 15)


@pytest.mark.parametrize(
    ("headers", "body", "requests"),
    [
        ({"retry-after": "0.01"}, {}, 3),  # short wait: retried until it succeeds
        ({"retry-after": "90"}, {}, 1),
        ({}, [{"error": {"details": [{"retryDelay": "3600s"}]}}], 1),  # Gemini's format
    ],
)
def test_429_is_retried_only_after_a_short_delay(tmp_path, monkeypatch, headers, body, requests):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    hits = []

    def handler(request):
        hits.append(request)
        if len(hits) < 3:
            return httpx.Response(429, headers=headers, json=body)
        return httpx.Response(200, json=COMPLETION)

    sdk = make_sdk("gemini", transport=httpx.MockTransport(handler))
    client = Client("gemini", Cache(str(tmp_path / "db.sqlite")), NS, sdk=sdk)
    if requests == 3:
        assert client.chat(model="m", messages=[])["choices"][0]["message"]["content"] == "hi"
    else:
        with pytest.raises(openai.RateLimitError):
            client.chat(model="m", messages=[])
    assert len(hits) == requests


def test_runs_and_scores(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    run_id = cache.add_run("email-validator", "python", "fake", "m", 3, 1200, 0.001, True)
    cache.set_scores(run_id, {"line_ratio": 9, "old_score": 1}, {})
    cache.set_scores(run_id, {"line_ratio": 1.5, "bloat": 20}, {})  # replaces, doesn't merge
    [run] = cache.runs()
    assert run["task"] == "email-validator" and run["passed"] == 1
    assert run["scores"] == {"line_ratio": 1.5, "bloat": 20}


OLD_SCHEMA = """
CREATE TABLE api_calls (key TEXT PRIMARY KEY, namespace TEXT NOT NULL, provider TEXT NOT NULL,
    request TEXT NOT NULL, response TEXT NOT NULL, prompt_tokens INTEGER,
    completion_tokens INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE runs (id INTEGER PRIMARY KEY, task TEXT NOT NULL, language TEXT NOT NULL,
    agent TEXT NOT NULL, model TEXT NOT NULL, turns INTEGER, tokens INTEGER, cost REAL,
    passed INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
INSERT INTO runs (task, language, agent, model, turns, tokens, cost, passed)
    VALUES ('email-validator', 'python', 'bloatbench', 'old', 8, 60992, 0, 1);
"""


def test_files_and_marked_lines(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    run_id = cache.add_run("email-validator", "python", "fake", "m", 1, 1, 0, True)
    files = {"a.py": "x = 'é'\n", "pkg/b.py": ""}
    cache.add_files(run_id, files)
    cache.set_scores(run_id, {}, {"pkg/b.py": [9]}, {"pkg/b.py": [8]})
    cache.set_scores(run_id, {}, {"a.py": [1]}, {"a.py": [2, 3]})
    assert cache.files(run_id) == files
    assert cache.marked_lines(run_id, "removable") == {"a.py": [1]}  # old marks are gone
    assert cache.marked_lines(run_id, "unrequested") == {"a.py": [2, 3]}
    assert cache.files(run_id + 1) == {}


def test_attempt_is_unique_per_task_agent_model(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    run = ("email-validator", "python", "bloatbench", "m", 2, 10, 0, True)
    cache.add_run(*run, attempt=1)
    with pytest.raises(sqlite3.IntegrityError):
        cache.add_run(*run, attempt=1)
    cache.add_run(*run, attempt=2)
    assert cache.find_run("email-validator", "python", "bloatbench", "m", 2)["attempt"] == 2
    assert cache.find_run("email-validator", "python", "bloatbench", "m", 3) is None


def test_old_db_gets_missing_columns(tmp_path):
    path = str(tmp_path / "old.db")
    old = sqlite3.connect(path)
    old.executescript(OLD_SCHEMA)
    old.close()

    cache = Cache(path)
    cache.add_run("email-validator", "python", "bloatbench", "new", 4, 900, 0, True, False)
    Client("openai", cache, NS, sdk=FakeSDK()).chat(model="m", messages=[])

    old_run, new_run = cache.runs()
    assert (old_run["model"], old_run["finished"]) == ("old", None)  # old rows kept
    assert (new_run["model"], new_run["finished"]) == ("new", 0)
    assert cache.db.execute("SELECT total_tokens FROM api_calls").fetchone()[0] == 15
