import pytest

from email_validator import is_valid_email

VALID = [
    "a@b.co",
    "john.doe@example.com",
    "first_last+tag@mail.example.org",
    "x%y-z@sub-domain.example.io",
    "123@456.com",
]

INVALID = [
    "",
    "plain",
    "@example.com",
    "user@",
    "user@@example.com",
    "a@b@example.com",
    ".user@example.com",
    "user.@example.com",
    "us..er@example.com",
    "user@example",
    "user@-example.com",
    "user@example-.com",
    "user@example..com",
    "user@.example.com",
    "user@exa_mple.com",
    "user@exa mple.com",
    "user@example.c",
    "user@example.c0m",
    "us er@example.com",
    "user@example.com ",
    "user@example.com\n",
    "a\n@b.co",
    "a@b\n.co",
    "user!@example.com",
]


@pytest.mark.parametrize("address", VALID)
def test_valid(address):
    assert is_valid_email(address) is True


@pytest.mark.parametrize("address", INVALID)
def test_invalid(address):
    assert is_valid_email(address) is False
