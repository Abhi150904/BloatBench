Implement `unique_slugs(titles: list[str]) -> list[str]` in `slugs.py`.

It returns one slug per title, in order, using `slugify` from the same file. The first title with a given slug keeps it; later titles with the same slug get `-2`, `-3` and so on appended, counted per slug. For example, `["Hello World", "Other", "hello, world!"]` gives `["hello-world", "other", "hello-world-2"]`. No title slugifies to a slug that already ends in `-` and a number.
