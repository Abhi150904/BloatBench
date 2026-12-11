import shlex
import subprocess
from pathlib import Path

from bloatbench.adapters.base import Agent, AgentResult


class CommandAgent(Agent):
    """Any CLI agent via a template, e.g. `aider --yes --message {prompt}`."""

    def __init__(self, template: str, timeout: int = 900):
        self.name = template.split()[0]
        self.template = template
        self.timeout = timeout

    def run(self, workdir: Path, prompt: str) -> AgentResult:
        # Split first, then fill in: the prompt stays one argument and never reaches a shell.
        args = [part.replace("{prompt}", prompt) for part in shlex.split(self.template)]
        subprocess.run(args, cwd=workdir, timeout=self.timeout, check=False)
        # shortcut: CLI agents don't report turns/tokens/cost; parse their output per agent later.
        return AgentResult()
