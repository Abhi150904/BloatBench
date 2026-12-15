import pytest

from ranges import ranges_overlap

OVERLAPPING = [
    (1, 5, 3, 9),  # partly
    (1, 9, 3, 5),  # one inside the other
    (2, 6, 2, 6),  # the same range
    (1, 5, 5, 9),  # touching at an end
    (5, 9, 1, 5),
    (3, 3, 3, 3),  # single points
    (3, 3, 1, 5),
    (1, 5, 5, 5),
    (-4, -1, -1, 2),
]
APART = [
    (1, 4, 5, 9),  # next to each other, but no shared point
    (5, 9, 1, 4),
    (1, 2, 8, 9),
    (3, 3, 4, 4),
]


@pytest.mark.parametrize("ranges", OVERLAPPING)
def test_overlapping(ranges):
    assert ranges_overlap(*ranges) is True


@pytest.mark.parametrize("ranges", APART)
def test_apart(ranges):
    assert ranges_overlap(*ranges) is False
