import pytest

from retry import retry


class Flaky:
    """Raises ValueError("failure N") on its first `failures` calls, then returns `result`."""

    def __init__(self, failures, result="ok"):
        self.failures, self.result, self.calls = failures, result, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise ValueError(f"failure {self.calls}")
        return self.result


def test_first_success_is_returned_at_once():
    fn = Flaky(0)
    assert retry(fn, 3) == "ok" and fn.calls == 1


def test_retries_until_success():
    fn = Flaky(2)
    assert retry(fn, 3) == "ok" and fn.calls == 3


def test_falsy_results_are_results():
    for result in (None, 0, "", []):
        fn = Flaky(1, result)
        assert retry(fn, 3) == result and fn.calls == 2


def test_last_error_is_reraised_after_all_attempts():
    fn = Flaky(10)
    with pytest.raises(ValueError, match="^failure 4$"):
        retry(fn, 4)
    assert fn.calls == 4


def test_single_attempt():
    fn = Flaky(1)
    with pytest.raises(ValueError, match="^failure 1$"):
        retry(fn, 1)
    assert fn.calls == 1
