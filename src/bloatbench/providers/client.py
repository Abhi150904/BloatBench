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

    Identical requests within one namespace (see run_namespace) are served from the cache:
    a resumed attempt replays its own responses, a new attempt makes fresh calls.
    """

    def __init__(self, provider: str, cache: Cache, namespace: str, sdk: OpenAI | None = None):
        self.provider = provider
        self.cache = cache
        self.namespace = namespace
        self.sdk = sdk or make_sdk(provider)

    def chat(self, **request) -> dict:
        blob = json.dumps(
            {"namespace": self.namespace, "provider": self.provider, **request}, sort_keys=True
        )
        key = hashlib.sha256(blob.encode()).hexdigest()
        if (cached := self.cache.get_call(key)) is not None:
            return cached
        response = self.sdk.chat.completions.create(**request).model_dump(mode="json")
        self.cache.put_call(key, self.namespace, self.provider, request, response)
        return response
