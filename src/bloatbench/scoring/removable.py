import re
import sys
from collections import deque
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


def _without(source: bytes, node: Node) -> bytes:
    """Replace `node` with a no-op of the same length, so other nodes' positions stay valid."""
    blank = re.sub(rb"[^\n]", b" ", source[node.start_byte + 1 : node.end_byte])
    return source[: node.start_byte] + b"0" + blank + source[node.end_byte :]


def removable_scores(
    agent: dict[str, str], starter: dict[str, str], tests_pass: Callable[[dict[str, str]], bool]
) -> dict[str, float]:
    """Delete each top-level block the agent added and see whether the hidden tests still pass.

    A block that is needed has its inner statements tried next, after all larger blocks. Each
    level goes bottom-up and leaves removable code out, so unused code that depends on other
    unused code is found too, and everything counted can be removed together.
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
    while queue:
        path, node, top_level = queue.popleft()
        lines = sum(node.start_byte <= start < node.end_byte for start in line_starts[path])
        if not lines:  # a comment or docstring
            continue
        if top_level:
            checked += lines
        if runs == MAX_TEST_RUNS:
            unchecked_blocks += 1
            checked -= lines
            continue
        runs += 1
        print(f"scoring: test run {runs}/{MAX_TEST_RUNS}", file=sys.stderr)
        without = _without(files[path].encode(), node).decode()
        if tests_pass({**files, path: without}):
            files[path] = without
            removable += lines
        else:
            inner = reversed(list(_inner_statements(node)))
            queue.extend((path, statement, False) for statement in inner)
    return {
        "removable_lines": removable,
        "removable_share": removable / checked if checked else 0.0,
        "unchecked_blocks": unchecked_blocks,
    }
