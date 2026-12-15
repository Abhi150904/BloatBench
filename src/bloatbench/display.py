from rich import box
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

COLUMNS = (
    "id task model attempt pass turns tokens cost line_ratio removable% doc_lines invalid_calls"
).split()


def _row(run: dict) -> list[str]:
    scores = run["scores"]
    return [
        str(run["id"]),
        f"{run['task']}/{run['language']}",
        run["model"],
        "-" if run["attempt"] is None else str(run["attempt"]),
        ("yes" if run["passed"] else "no") + (" (unfinished)" if run["finished"] == 0 else ""),
        str(run["turns"]),
        str(run["tokens"]),
        # The judge's cost is a score, so rescoring replaces it instead of adding to it again.
        "?" if run["cost"] is None else f"${run['cost'] + scores.get('judge_cost', 0):.4f}",
        f"{scores['line_ratio']:.2f}" if "line_ratio" in scores else "-",
        f"{scores['removable_share']:.0%}" if "removable_share" in scores else "-",
        f"{scores['doc_lines']:g}" if "doc_lines" in scores else "-",
        str(run["invalid_tool_calls"] or 0),
    ]


def run_table(runs: list[dict]) -> str:
    rows = [COLUMNS, *map(_row, runs)]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def print_side_by_side(
    path: str, agent: str, reference: str, removable: list[int], unrequested: list[int]
) -> None:
    """Print both versions of a file, marking removable lines `-` and unrequested ones `?`."""
    marked = Text()
    for number, line in enumerate(agent.split("\n"), 1):
        r, u = number in removable, number in unrequested
        style = "red" if r else "yellow" if u else ""
        marked.append(f"{'-' if r else ' '}{'?' if u else ' '} {line}\n", style)
    # "fold" wraps long words; the default cuts them off, which would hide code.
    headers = ("agent (- removable, ? unrequested)", "reference")
    columns = (Column(h, overflow="fold") for h in headers)
    table = Table(*columns, title=path, box=box.SIMPLE)
    table.add_row(marked, Text(reference))
    Console().print(table)
