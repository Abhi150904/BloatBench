Implement `is_valid_email(address: str) -> bool` in `email_validator.py`.

An address is valid when it is `local@domain` with exactly one `@`, and:

- The local part is one or more dot-separated pieces. Each piece is one or more of: letters, digits, `_`, `%`, `+`, `-`. So no leading, trailing or double dots.
- The domain is two or more dot-separated labels. Each label is letters, digits and `-`, and does not start or end with `-`.
- The last label (the TLD) is at least two letters only.
- No whitespace anywhere.

Return `True` for valid addresses and `False` otherwise. Do not raise.
