import pytest

from pagination import paginate

ITEMS = list(range(10))


@pytest.mark.parametrize(
    ("page", "size", "expected"),
    [
        (1, 3, [0, 1, 2]),
        (2, 3, [3, 4, 5]),
        (3, 3, [6, 7, 8]),
        (4, 3, [9]),
        (5, 3, []),
        (1, 10, ITEMS),
        (1, 25, ITEMS),
        (2, 10, []),
        (10, 1, [9]),
    ],
)
def test_paginate(page, size, expected):
    assert paginate(ITEMS, page, size) == expected


def test_empty_list():
    assert paginate([], 1, 5) == []
