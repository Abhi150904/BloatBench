from pathlib import Path

from bloatbench.adapters.base import Agent, AgentResult
from bloatbench.agent.loop import run_loop
from bloatbench.runner.sandbox import docker_run


class ModelAgent(Agent):
    """BloatBench's own agent loop over any OpenAI-compatible model."""

    name = "bloatbench"

    def __init__(self, client, model: str, image: str):
        self.client = client
        self.model = model
        self.image = image

    def run(self, workdir: Path, prompt: str) -> AgentResult:
        def run_command(command: str) -> str:
            proc = docker_run(self.image, workdir, command)
            return f"exit code {proc.returncode}\n{proc.stdout}"

        return run_loop(self.client, self.model, workdir, prompt, run_command)
