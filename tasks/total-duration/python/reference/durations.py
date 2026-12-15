import re


def parse_duration(text: str) -> int:
    """Seconds in a duration like "1h30m", "45s" or "2h5s". Raises ValueError if malformed."""
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text)
    if not text or match is None:
        raise ValueError(f"bad duration: {text!r}")
    hours, minutes, seconds = (int(n or 0) for n in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def total_duration(durations: list[str]) -> int:
    return sum(map(parse_duration, durations))
