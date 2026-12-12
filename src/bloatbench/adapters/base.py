from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AgentResult:
    turns: int = 0
    tokens: int = 0
    cost: float = 0.0
    finished: bool | None = None  # False when the agent hit its turn limit; None if unknown


class Agent(ABC):
    """Contract: work on the files in `workdir` to satisfy `prompt`, then return.

    BloatBench scores whatever is left in `workdir` afterwards.
    """

    name: str

    @abstractmethod
    def run(self, workdir: Path, prompt: str) -> AgentResult: ...
