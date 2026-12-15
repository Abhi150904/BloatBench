import difflib

from bloatbench.parsing.parser import captures


def code_lines(source: str) -> dict[int, set[int]]:
    """Each logical line by start byte, with the rows (from 1) it covers.

    No blanks, comments or docstrings; a wrapped line counts once. A compound statement such
    as `def` or `if` covers only its header: its body's lines are logical lines of their own.
    """
    docstrings = {node.start_byte for node in captures(source, "docstring")}
    lines = {}
    for node in captures(source, "line"):
        if node.start_byte in docstrings:
            continue
        body = next((c for c in node.children if c.type == "block"), None)
        end = body.prev_sibling.end_point.row if body else node.end_point.row
        lines[node.start_byte] = set(range(node.start_point.row + 1, end + 2))
    return lines


def _changed_rows(old: str, new: str) -> set[int]:
    """Rows (from 1) of `new` that were added or changed since `old`."""
    matcher = difflib.SequenceMatcher(None, old.split("\n"), new.split("\n"), autojunk=False)
    return {
        row + 1
        for tag, _, _, first, last in matcher.get_opcodes()
        if tag in ("replace", "insert")
        for row in range(first, last)
    }


def changed_code_lines(old: str, new: str) -> dict[int, set[int]]:
    """The logical lines of `new` that touch a row added or changed since `old`."""
    changed = _changed_rows(old, new)
    return {start: rows for start, rows in code_lines(new).items() if rows & changed}


def changed_doc_lines(old: str, new: str) -> set[int]:
    """Non-blank rows of `new` holding a comment or docstring, added or changed since `old`.

    A row with code and a trailing comment counts here too.
    """
    rows = {
        row
        for name in ("comment", "docstring")
        for node in captures(new, name)
        for row in range(node.start_point.row + 1, node.end_point.row + 2)
    }
    blank = {n for n, line in enumerate(new.split("\n"), 1) if not line.strip()}
    return (rows - blank) & _changed_rows(old, new)


def line_scores(
    agent: dict[str, str], reference: dict[str, str], starter: dict[str, str]
) -> dict[str, float]:
    """Code and doc lines added or changed against the starter, by the agent and the reference."""

    def count(files: dict[str, str], changed) -> int:
        return sum(
            len(changed(starter.get(path, ""), text))
            for path, text in files.items()
            if path.endswith(".py")
        )

    agent_lines, reference_lines = (
        count(agent, changed_code_lines),
        count(reference, changed_code_lines),
    )
    doc_lines, reference_doc_lines = (
        count(agent, changed_doc_lines),
        count(reference, changed_doc_lines),
    )
    return {
        "agent_lines": agent_lines,
        "reference_lines": reference_lines,
        "line_ratio": agent_lines / reference_lines,
        "doc_lines": doc_lines,
        "reference_doc_lines": reference_doc_lines,
    }
