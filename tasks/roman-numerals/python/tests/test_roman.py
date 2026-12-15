import pytest

from roman import roman_to_int

CASES = [
    ("I", 1),
    ("III", 3),
    ("IV", 4),
    ("IX", 9),
    ("XIV", 14),
    ("XL", 40),
    ("LVIII", 58),
    ("XC", 90),
    ("CD", 400),
    ("CDXLIV", 444),
    ("CM", 900),
    ("MCMXCIV", 1994),
    ("MMXXIV", 2024),
    ("MMMDCCCLXXXVIII", 3888),
    ("MMMCMXCIX", 3999),
]


@pytest.mark.parametrize(("numeral", "value"), CASES)
def test_roman_to_int(numeral, value):
    assert roman_to_int(numeral) == value
