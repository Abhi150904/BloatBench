from pathlib import Path

import tree_sitter_python
from tree_sitter import Language, Node, Parser, Query, QueryCursor

PYTHON = Language(tree_sitter_python.language())
QUERY = Query(PYTHON, (Path(__file__).parent / "queries/python.scm").read_text(encoding="utf-8"))


def captures(source: str, name: str) -> list[Node]:
    """Nodes captured as @name in queries/python.scm, in source order."""
    root = Parser(PYTHON).parse(source.encode()).root_node
    return sorted(QueryCursor(QUERY).captures(root).get(name, []), key=lambda n: n.start_byte)
