import pytest

from bloatbench.config import PROVIDERS


@pytest.fixture(autouse=True)
def docker_is_up(monkeypatch):
    """CLI tests fake Docker; the one real check is tested on its own."""
    monkeypatch.setattr("bloatbench.cli.check_docker", lambda: None)


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """config loads .env; without its keys, no test can make a real (paid) call."""
    for provider in PROVIDERS.values():
        if provider["key_env"]:
            monkeypatch.delenv(provider["key_env"], raising=False)
