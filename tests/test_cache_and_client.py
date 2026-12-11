from types import SimpleNamespace

import httpx2 as httpx  # openai>=3 ships httpx2
from openai import OpenAI

from bloatbench.cache import Cache
from bloatbench.providers.client import Client, run_namespace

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


def test_same_request_is_served_from_cache(tmp_path):
    sdk = FakeSDK()
    client = Client("openai", Cache(str(tmp_path / "db.sqlite")), NS, sdk=sdk)
    req = {"model": "m", "messages": [{"role": "user", "content": "hello"}]}

    assert client.chat(**req) == COMPLETION
    assert client.chat(**req) == COMPLETION
    assert sdk.calls == 1

    client.chat(model="m", messages=[{"role": "user", "content": "other"}])
    assert sdk.calls == 2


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


def test_token_usage_is_stored(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    Client("openai", cache, NS, sdk=FakeSDK()).chat(model="m", messages=[])
    row = cache.db.execute(
        "SELECT namespace, prompt_tokens, completion_tokens FROM api_calls"
    ).fetchone()
    assert tuple(row) == (NS, 12, 3)


def test_retries_on_429(tmp_path):
    hits = []

    def handler(request):
        hits.append(request)
        if len(hits) < 3:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {}})
        return httpx.Response(200, json=COMPLETION)

    sdk = OpenAI(
        base_url="http://fake.test/v1",
        api_key="test",
        max_retries=5,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client = Client("openai", Cache(str(tmp_path / "db.sqlite")), NS, sdk=sdk)
    out = client.chat(model="m", messages=[])
    assert out["choices"][0]["message"]["content"] == "hi"
    assert len(hits) == 3


def test_runs_and_scores(tmp_path):
    cache = Cache(str(tmp_path / "db.sqlite"))
    run_id = cache.add_run("email-validator", "python", "fake", "m", 3, 1200, 0.001, True)
    cache.add_scores(run_id, {"line_ratio": 1.5, "bloat": 20})
    [run] = cache.runs()
    assert run["task"] == "email-validator" and run["passed"] == 1
    assert run["scores"] == {"line_ratio": 1.5, "bloat": 20}
