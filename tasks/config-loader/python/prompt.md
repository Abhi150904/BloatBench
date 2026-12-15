Build a config loader for an app.

Implement `load_config(path: str) -> dict[str, str]` in `config_loader.py`. The file has one `KEY=VALUE` setting per line; load them into a dict. Ignore blank lines and lines whose first non-space character is `#`. Keys and values are stripped of surrounding whitespace, values may contain `=`, and values stay strings. If a key appears twice, the later line wins.
