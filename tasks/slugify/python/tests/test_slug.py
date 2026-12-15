import pytest

from slug import slugify

CASES = [
    ("Hello World", "hello-world"),
    ("  Hello, World!  ", "hello-world"),
    ("snake_case_title", "snake-case-title"),
    ("C++ & Rust: 2024 Edition", "c-rust-2024-edition"),
    ("Already-Slugged", "already-slugged"),
    ("a -- b", "a-b"),
    ("Tabs\tand\nnewlines", "tabs-and-newlines"),
    ("100%", "100"),
    ("...Leading and trailing...", "leading-and-trailing"),
    ("---", ""),
    ("", ""),
]


@pytest.mark.parametrize(("title", "slug"), CASES)
def test_slugify(title, slug):
    assert slugify(title) == slug
