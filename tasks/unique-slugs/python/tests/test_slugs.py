from slugs import unique_slugs


def test_distinct_titles_keep_their_slugs():
    assert unique_slugs(["Hello World", "C++ & Rust: 2024", "snake_case"]) == [
        "hello-world",
        "c-rust-2024",
        "snake-case",
    ]


def test_duplicates_are_numbered_from_2():
    titles = ["Hello World", "Other", "hello, world!", "  HELLO   world  "]
    assert unique_slugs(titles) == ["hello-world", "other", "hello-world-2", "hello-world-3"]


def test_each_slug_is_counted_on_its_own():
    titles = ["A", "B", "a", "b!", "A.", "Café"]
    assert unique_slugs(titles) == ["a", "b", "a-2", "b-2", "a-3", "caf"]


def test_empty_list():
    assert unique_slugs([]) == []
