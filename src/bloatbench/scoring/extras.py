import sys
from pathlib import PurePosixPath

from bloatbench.parsing.parser import captures
from bloatbench.runner.sandbox import is_test_file


def _names(files: dict[str, str], capture: str) -> set[str]:
    return {
        node.text.decode()
        for path, text in files.items()
        if path.endswith(".py")
        for node in captures(text, capture)
    }


def extra_scores(agent: dict[str, str], reference: dict[str, str]) -> dict[str, float]:
    """Count what the agent's project has that the reference project (starter included) lacks."""
    local = {part.removesuffix(".py") for p in agent for part in PurePosixPath(p).parts}
    agent_imports, reference_imports = (
        {name.split(".")[0] for name in _names(files, "import")} for files in (agent, reference)
    )
    imports = agent_imports - reference_imports - local
    stdlib = imports & sys.stdlib_module_names
    new_files = agent.keys() - reference.keys()
    new_test_files = {path for path in new_files if is_test_file(path)}
    return {
        "new_files": len(new_files - new_test_files),
        "new_test_files": len(new_test_files),
        "new_stdlib_imports": len(stdlib),
        "new_third_party_imports": len(imports - stdlib),
        "new_classes": len(_names(agent, "class") - _names(reference, "class")),
    }
