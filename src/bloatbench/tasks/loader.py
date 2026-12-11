from dataclasses import dataclass
from pathlib import Path

import yaml

TYPES = {"simple", "tempting", "fix-a-bug", "use-whats-there"}
LANGUAGES = {"python", "typescript", "go"}


@dataclass
class Task:
    id: str
    type: str
    language: str
    image: str
    test_command: str
    reference: str
    path: Path

    @property
    def prompt(self) -> str:
        return (self.path / "prompt.md").read_text(encoding="utf-8")


def load_task(path: Path) -> Task:
    data = yaml.safe_load((path / "task.yaml").read_text(encoding="utf-8"))
    task = Task(**data, path=path)  # missing or unknown keys raise TypeError
    if task.type not in TYPES or task.language not in LANGUAGES:
        raise ValueError(f"{path}: bad type {task.type!r} or language {task.language!r}")
    for sub in ("starter", "tests", task.reference):
        if not (path / sub).exists():
            raise ValueError(f"{path}: missing {sub}")
    return task


def load_tasks(root: Path) -> list[Task]:
    return [load_task(p.parent) for p in sorted(root.glob("*/*/task.yaml"))]
