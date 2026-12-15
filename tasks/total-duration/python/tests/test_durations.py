import pytest

from durations import total_duration


def test_total():
    assert total_duration(["1h30m", "45s", "2h5s", "90m"]) == 5400 + 45 + 7205 + 5400


def test_single_units_and_zero():
    assert total_duration(["3h"]) == 10800
    assert total_duration(["0s", "0m"]) == 0


def test_empty_list():
    assert total_duration([]) == 0


@pytest.mark.parametrize("bad", ["", "1x", "30m1h", "1h 30m", "h", "1.5h", "-5s"])
def test_rejects_what_parse_duration_rejects(bad):
    with pytest.raises(ValueError):
        total_duration(["1h", bad])
