import re


def slugify(title: str) -> str:
    """Lowercase; each run of characters other than a-z and 0-9 becomes one hyphen."""
    # No hyphens are left at the ends.
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def unique_slugs(titles: list[str]) -> list[str]:
    raise NotImplementedError
