from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AgentResult:
    turns: int = 0
    tokens: int = 0
    cost: float | None = None  # USD; None if unknown
    finished: bool | None = None  # False if stopped before saying done; None if unknown
    invalid_tool_calls: int = 0  # replies the provider rejected as malformed tool calls


class Agent(ABC):
    """Contract: work on the files in `workdir` to satisfy `prompt`, then return.

    BloatBench scores whatever is left in `workdir` afterwards.
    """

    name: str

    @abstractmethod
    def run(self, workdir: Path, prompt: str) -> AgentResult: ...
