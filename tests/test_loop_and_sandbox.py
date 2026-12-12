import json
import shutil
import subprocess
from pathlib import Path

import httpx2
import openai
import pytest

from bloatbench.adapters.base import Agent, AgentResult
from bloatbench.agent.loop import MAX_TURNS, RETRY_NUDGE, TOOLS, run_loop
from bloatbench.runner import sandbox
from bloatbench.tasks.loader import load_task

TASK = load_task(Path(__file__).parent.parent / "tasks" / "email-validator" / "python")


def call(name, **args):
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class ScriptedClient:
    """Fake Client: returns the given assistant messages in order (repeating the last one)."""

    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []

    def chat(self, **request):
        self.requests.append(request)
        message = self.messages.pop(0) if len(self.messages) > 1 else self.messages[0]
        return {"choices": [{"message": message}], "usage": {"total_tokens": 10}}


def tool_use_failed():
    response = httpx2.Response(400, request=httpx2.Request("POST", "http://x"))
    body = {"message": "Failed to call a function", "code": "tool_use_failed"}
    return openai.BadRequestError("Error code: 400", response=response, body=body)


class FlakyClient(ScriptedClient):
    """Fake Client whose first `failures` calls are rejected as malformed tool calls."""

    def __init__(self, failures, *messages):
        super().__init__(*messages)
        self.failures = failures
        self.sent = []  # snapshot of the messages in every request, failed ones included

    def chat(self, **request):
        self.sent.append(list(request["messages"]))
        if self.failures:
            self.failures -= 1
            raise tool_use_failed()
        return super().chat(**request)


def test_rejected_tool_call_is_retried(tmp_path):
    client = FlakyClient(2, {"content": "done"})
    result = run_loop(client, "m", tmp_path, "do it", lambda c: "")
    assert (result.finished, result.turns, result.invalid_tool_calls) == (True, 1, 2)


def test_retry_carries_a_nudge_that_leaves_the_history(tmp_path):
    client = FlakyClient(
        2, {"content": None, "tool_calls": [call("list_files")]}, {"content": "done"}
    )
    run_loop(client, "m", tmp_path, "do it", lambda c: "")

    first, retry1, retry2, turn2 = client.sent
    assert RETRY_NUDGE not in first
    assert retry1 == retry2 == [*first, RETRY_NUDGE]  # added once, not once per retry
    assert RETRY_NUDGE not in turn2 and turn2[: len(first)] == first


def test_run_ends_unfinished_when_tool_calls_keep_failing(tmp_path):
    client = FlakyClient(99, {"content": "done"})
    result = run_loop(client, "m", tmp_path, "do it", lambda c: "")
    assert (result.finished, result.turns, result.invalid_tool_calls) == (False, 1, 3)
    assert client.failures == 96  # one try plus two retries, then stop


def test_other_bad_requests_still_raise(tmp_path):
    class BadKey(ScriptedClient):
        def chat(self, **request):
            error = tool_use_failed()
            error.code = "invalid_api_key"
            raise error

    with pytest.raises(openai.BadRequestError):
        run_loop(BadKey(), "m", tmp_path, "do it", lambda c: "")


def test_loop_runs_tools_until_final_message(tmp_path):
    client = ScriptedClient(
        {"content": None, "tool_calls": [call("write_file", path="a.py", content="x = 1\n")]},
        {"content": None, "tool_calls": [call("read_file", path="../secret.txt")]},
        {"content": None, "tool_calls": [call("run_command", command="pytest")]},
        {"content": "done"},
    )
    commands = []
    result = run_loop(client, "m", tmp_path, "do it", lambda c: commands.append(c) or "ok")

    assert (tmp_path / "a.py").read_text() == "x = 1\n"
    assert commands == ["pytest"]
    assert (result.turns, result.tokens, result.finished) == (4, 40, True)
    tool_outputs = [m["content"] for m in client.requests[-1]["messages"] if m["role"] == "tool"]
    assert tool_outputs[0] == "wrote a.py"
    assert tool_outputs[1].startswith("error: path outside the project")
    assert tool_outputs[2] == "ok"


def test_loop_stops_after_max_turns(tmp_path):
    client = ScriptedClient({"content": None, "tool_calls": [call("list_files")]})
    result = run_loop(client, "m", tmp_path, "do it", lambda c: "")
    assert result.turns == MAX_TURNS and len(client.requests) == MAX_TURNS
    assert result.finished is False


def test_tool_calls_are_echoed_with_provider_extras(tmp_path):
    gemini_call = {**call("list_files"), "extra_content": {"google": {"thought_signature": "sig"}}}
    client = ScriptedClient({"content": None, "tool_calls": [gemini_call]}, {"content": "done"})
    run_loop(client, "m", tmp_path, "do it", lambda c: "")
    [assistant] = [m for m in client.requests[-1]["messages"] if m.get("tool_calls")]
    assert assistant["tool_calls"] == [gemini_call]


def test_no_arg_tools_have_no_parameters_schema():
    schemas = {t["function"]["name"]: t["function"] for t in TOOLS}
    assert "parameters" not in schemas["list_files"]
    assert all(s["parameters"]["properties"] for n, s in schemas.items() if n != "list_files")


class CopyAgent(Agent):
    """Fake agent: checks it can't see hidden tests, then copies in a solution."""

    name = "copy"

    def __init__(self, solution_dir: Path):
        self.solution_dir = solution_dir

    def run(self, workdir, prompt):
        assert not list(workdir.rglob("test_*")), "hidden tests visible to the agent"
        for f in self.solution_dir.iterdir():
            shutil.copy(f, workdir)
        return AgentResult(turns=1)


def test_hidden_tests_reach_scoring_but_not_agent_or_files(monkeypatch):
    seen = {}

    def fake_docker_run(image, workdir, command):
        seen.update(image=image, command=command, files=sorted(p.name for p in workdir.iterdir()))
        return subprocess.CompletedProcess([], 0, stdout="1 passed")

    monkeypatch.setattr(sandbox, "docker_run", fake_docker_run)
    result = sandbox.run_task(TASK, CopyAgent(TASK.path / "reference"))

    assert seen["image"] == TASK.image and seen["command"] == TASK.test_command
    assert "test_email_validator.py" in seen["files"]
    assert result.passed and list(result.files) == ["email_validator.py"]


def test_tool_output_dirs_are_not_agent_files(monkeypatch):
    class JunkAgent(Agent):
        name = "junk"

        def run(self, workdir, prompt):
            for d in sandbox.SKIP_DIRS:
                (workdir / "sub" / d).mkdir(parents=True)
                (workdir / "sub" / d / "x.txt").write_text("junk")
            return AgentResult()

    monkeypatch.setattr(sandbox, "docker_run", lambda *a: subprocess.CompletedProcess([], 1, ""))
    assert list(sandbox.run_task(TASK, JunkAgent()).files) == ["email_validator.py"]


def docker_running() -> bool:
    return (
        bool(shutil.which("docker"))
        and subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    )


needs_docker = pytest.mark.skipif(not docker_running(), reason="Docker is not running")


@pytest.fixture(scope="module")
def images():
    sandbox.build_images(Path(__file__).parent.parent / "docker")  # cached after the first build


@needs_docker
def test_containers_have_no_network(images, tmp_path):
    proc = sandbox.docker_run(TASK.image, tmp_path, "ls /sys/class/net")
    assert proc.stdout.split() == ["lo"]


@needs_docker
@pytest.mark.parametrize(("solution", "passed"), [("reference", True), ("starter", False)])
def test_run_task_in_docker(images, solution, passed):
    result = sandbox.run_task(TASK, CopyAgent(TASK.path / solution))
    assert result.passed is passed, result.test_output
