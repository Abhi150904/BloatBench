import pytest

from bloatbench.config import PROVIDERS


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """config loads .env; without its keys, no test can make a real (paid) call."""
    for provider in PROVIDERS.values():
        if provider["key_env"]:
            monkeypatch.delenv(provider["key_env"], raising=False)
