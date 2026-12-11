import re

PIECE = r"[A-Za-z0-9_%+-]+"
LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
EMAIL = re.compile(rf"{PIECE}(?:\.{PIECE})*@(?:{LABEL}\.)+[A-Za-z]{{2,}}")


def is_valid_email(address: str) -> bool:
    return EMAIL.fullmatch(address) is not None
