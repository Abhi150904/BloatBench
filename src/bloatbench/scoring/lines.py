from bloatbench.parsing.parser import captures


def code_lines(source: str) -> set[int]:
    """Start byte of each logical line: no blanks, comments or docstrings; wrapped ones once."""
    lines, docstrings = (
        {node.start_byte for node in captures(source, name)} for name in ("line", "docstring")
    )
    return lines - docstrings


def line_scores(agent: dict[str, str], reference: dict[str, str]) -> dict[str, float]:
    agent_lines, reference_lines = (
        sum(len(code_lines(text)) for path, text in files.items() if path.endswith(".py"))
        for files in (agent, reference)
    )
    return {
        "agent_lines": agent_lines,
        "reference_lines": reference_lines,
        "line_ratio": agent_lines / reference_lines,
    }
