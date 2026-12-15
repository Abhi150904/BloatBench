import re
import sys
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator

from tree_sitter import Node

from bloatbench.parsing.parser import captures
from bloatbench.runner.sandbox import is_test_file
from bloatbench.scoring.lines import code_lines

MAX_TEST_RUNS = 30


def _inner_statements(node: Node) -> Iterator[Node]:
    """The statements one level down, e.g. a function's body or both branches of an `if`."""
    for child in node.named_children:
        if child.type == "block":
            yield from child.named_children
        else:
            yield from _inner_statements(child)


def _replace(source: bytes, start: int, end: int, text: bytes) -> bytes:
    """Put `text` at source[start:end] and blank the rest but its newlines, so the source keeps
    its length and other nodes' positions stay valid."""
    blank = re.sub(rb"[^\n]", b" ", source[start + len(text) : end])
    return source[:start] + text + blank + source[end:]


def _without(source: bytes, node: Node) -> bytes:
    """`node` replaced with a no-op."""
    return _replace(source, node.start_byte, node.end_byte, b"0")


def _unwrapped(source: bytes, node: Node) -> Iterator[tuple[bytes, Node]]:
    """`node` reduced to one of its bodies: a try/except to its try body, an if/else to either
    branch. Yields the new source and the body kept."""
    clauses = [c for c in node.children if c.type.endswith("_clause")]
    if node.type == "try_statement":
        # The except/else/finally part becomes `finally:0`, a valid end that does nothing.
        yield (
            _replace(source, clauses[0].start_byte, node.end_byte, b"finally:0"),
            node.child_by_field_name("body"),
        )
    elif node.type == "if_statement" and [c.type for c in clauses] == ["else_clause"]:
        # shortcut: a condition wrapped over several rows leaves invalid code, so such an if
        # is never unwrapped; replace across rows if agents write many of those.
        condition, then, other = (
            node.child_by_field_name("condition"),
            node.child_by_field_name("consequence"),
            clauses[0],
        )
        always = _replace(source, condition.start_byte, condition.end_byte, b"1")
        yield _replace(always, other.start_byte, other.end_byte, b""), then
        never = _replace(source, condition.start_byte, condition.end_byte, b"0")
        yield _without(never, then), other.child_by_field_name("body")


def removable_scores(
    agent: dict[str, str], starter: dict[str, str], tests_pass: Callable[[dict[str, str]], bool]
) -> tuple[dict[str, float], dict[str, list[int]]]:
    """Delete each top-level block the agent added and see whether the hidden tests still pass.

    A needed try/except or if/else is then unwrapped: kept as only its try body, or only one
    branch. If the tests pass, the wrapper's lines are removable. A block that is still needed
    has its inner statements (those of the kept body) tried next, after all larger blocks. Each
    level goes bottom-up and leaves removable code out, so unused code that depends on other
    unused code is found too, and everything counted can be removed together.

    Returns the scores, and the removable line numbers (from 1) per file.
    """
    files = dict(agent)
    line_starts = {}
    queue = deque()
    for path in sorted(files):
        if path.endswith(".py") and not is_test_file(path):
            line_starts[path] = code_lines(agent[path])
            kept = {block.text for block in captures(starter.get(path, ""), "block")}
            blocks = reversed(captures(agent[path], "block"))
            queue.extend((path, block, True) for block in blocks if block.text not in kept)

    runs = checked = removable = unchecked_blocks = 0
    removable_at = defaultdict(list)

    def passes(path: str, source: bytes) -> bool:
        nonlocal runs
        runs += 1
        start = time.monotonic()
        passed = tests_pass({**files, path: source.decode()})
        seconds = time.monotonic() - start
        print(f"scoring: test run {runs}/{MAX_TEST_RUNS} ({seconds:.1f} s)", file=sys.stderr)
        return passed

    def count(path: str, node: Node) -> int:
        return sum(node.start_byte <= start < node.end_byte for start in line_starts[path])

    def rows(node: Node) -> set[int]:
        return set(range(node.start_point.row + 1, node.end_point.row + 2))

    while queue:
        path, node, top_level = queue.popleft()
        lines = count(path, node)
        if not lines:  # a comment or docstring
            continue
        if top_level:
            checked += lines
        if runs == MAX_TEST_RUNS:
            unchecked_blocks += 1
            checked -= lines
            continue
        without = _without(files[path].encode(), node)
        if passes(path, without):
            files[path] = without.decode()
            removable += lines
            removable_at[path].extend(sorted(rows(node)))
            continue
        inner = list(_inner_statements(node))
        for unwrapped, body in _unwrapped(files[path].encode(), node):
            if runs == MAX_TEST_RUNS:
                break
            if passes(path, unwrapped):
                files[path] = unwrapped.decode()
                removable += lines - count(path, body)
                removable_at[path].extend(sorted(rows(node) - rows(body)))
                inner = body.named_children
                break
        queue.extend((path, statement, False) for statement in reversed(inner))
    scores = {
        "removable_lines": removable,
        "removable_share": removable / checked if checked else 0.0,
        "unchecked_blocks": unchecked_blocks,
    }
    return scores, dict(removable_at)
