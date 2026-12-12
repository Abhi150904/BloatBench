import hashlib
import json
import os

from openai import OpenAI

from bloatbench.cache import Cache
from bloatbench.config import PROVIDERS


def make_sdk(provider: str) -> OpenAI:
    cfg = PROVIDERS[provider]
    key = os.environ[cfg["key_env"]] if cfg["key_env"] else "unused"
    # The SDK retries 429s (and 5xx) itself with exponential backoff, honoring Retry-After.
    return OpenAI(base_url=cfg["base_url"], api_key=key, max_retries=5)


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
