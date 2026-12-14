"""Check whether numbers are even."""

import logging

import yaml

# Nothing uses this logger.
logger = logging.getLogger(__name__)


class EvenError(ValueError):
    """Raised for bad input."""


class StrictEvenError(EvenError):
    pass


def is_even(
    n: int,
) -> bool:
    """Return True if n is even."""
    return n % 2 == 0


def load(text):
    return yaml.safe_load(text)
