Implement `slugify(title: str) -> str` in `slug.py`.

Turn a title into a URL slug:

- Lowercase it.
- Keep the letters `a`-`z` and digits `0`-`9`. Every run of other characters (spaces, punctuation, underscores) becomes a single hyphen.
- No leading or trailing hyphens.

Titles are ASCII. For example, `"  Hello, World!  "` becomes `"hello-world"`.
