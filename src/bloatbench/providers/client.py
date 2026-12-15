import hashlib
import json
import os
import re

from openai import DefaultHttpxClient, OpenAI

from bloatbench.cache import Cache
from bloatbench.config import PROVIDERS

MAX_RETRY_DELAY = 60  # seconds


def _refuse_long_waits(response) -> None:
    """Stop the SDK from retrying a 429 that asks for a long wait, e.g. a used-up daily quota."""
    if response.status_code != 429:
        return
    response.read()
    in_body = re.search(r'"retryDelay":\s*"([\d.]+)s"', response.text)  # Gemini
    delay = response.headers.get("retry-after") or (in_body and in_body[1])
    try:
        too_long = float(delay) > MAX_RETRY_DELAY
    except (TypeError, ValueError):  # no delay given, or an HTTP date: leave it to the SDK
        return
    if too_long:
        response.headers["x-should-retry"] = "false"  # the SDK obeys this header


def make_sdk(provider: str, transport=None, timeout: float = 600, max_retries: int = 5) -> OpenAI:
    cfg = PROVIDERS[provider]
    key = os.environ[cfg["key_env"]] if cfg["key_env"] else "unused"
    # The SDK retries 429s (and 5xx) itself with exponential backoff, honoring Retry-After.
    http = DefaultHttpxClient(transport=transport, event_hooks={"response": [_refuse_long_waits]})
    return OpenAI(
        base_url=cfg["base_url"],
        api_key=key,
        timeout=timeout,
        max_retries=max_retries,
        http_client=http,
    )


def run_namespace(task: str, language: str, agent: str, model: str, attempt: int) -> str:
    return f"{task}/{language}/{agent}/{model}/{attempt}"


class Client:
    """One chat client for every provider.

    Calls are cached by namespace (see run_namespace) and call number, so a resumed attempt
    replays its own responses in order even when tool output (timings, paths) has changed,
    and a new attempt makes fresh calls. The key also covers the model, tools and the opening
    messages (system + task prompt), so changing BloatBench's prompts never replays stale replies.
    """

    def __init__(self, provider: str, cache: Cache, namespace: str, sdk: OpenAI | None = None):
        self.provider = provider
        self.cache = cache
        self.namespace = namespace
        self.sdk = sdk or make_sdk(provider)
        self.calls = 0

    def chat(self, **request) -> dict:
        fingerprint = {**request, "messages": request.get("messages", [])[:2]}
        blob = json.dumps([self.namespace, self.provider, self.calls, fingerprint], sort_keys=True)
        key = hashlib.sha256(blob.encode()).hexdigest()
        response = self.cache.get_call(key)
        if response is None:
            response = self.sdk.chat.completions.create(**request).model_dump(mode="json")
            self.cache.put_call(key, self.namespace, self.provider, request, response)
        self.calls += 1  # only after success, so a retried call keeps its number on resume
        return response
