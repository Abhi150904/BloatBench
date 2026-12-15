import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx2
import openai
import pytest

from bloatbench import config
from bloatbench.adapters.base import Agent, AgentResult
from bloatbench.agent.loop import MAX_TURNS, RETRY_NUDGE, TOOLS, run_loop
from bloatbench.runner import sandbox
from bloatbench.scoring.score import score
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

    provider = "openai"

    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []

    def chat(self, **request):
        self.requests.append(request)
        message = self.messages.pop(0) if len(self.messages) > 1 else self.messages[0]
        return {
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 6, "total_tokens": 10},
        }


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


def test_model_options_reach_every_request(tmp_path, monkeypatch):
    monkeypatch.setitem(config.MODEL_OPTIONS, ("openai", "m"), {"reasoning_effort": "none"})
    client = ScriptedClient({"content": None, "tool_calls": [call("list_files")]}, {"content": ""})
    run_loop(client, "m", tmp_path, "do it", lambda c: "")
    assert [r["reasoning_effort"] for r in client.requests] == ["none", "none"]
    run_loop(client, "other", tmp_path, "do it", lambda c: "")
    assert "reasoning_effort" not in client.requests[-1]  # only for the listed model
    assert config.MODEL_OPTIONS["openai", "gpt-6-luna"] == {"reasoning_effort": "none"}


def test_cost_comes_from_the_price_table(tmp_path, monkeypatch):
    monkeypatch.setitem(config.PRICES, ("openai", "m"), (1.0, 10.0))
    client = ScriptedClient({"content": None, "tool_calls": [call("list_files")]}, {"content": ""})
    result = run_loop(client, "m", tmp_path, "do it", lambda c: "")
    assert result.cost == pytest.approx((12 * 1 + 8 * 10) / 1_000_000)  # 2 turns of 6 in, 4 out
    assert run_loop(client, "unlisted", tmp_path, "do it", lambda c: "").cost is None
    for model in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
        assert config.cost("groq", model, 1000, 1000) == 0
    assert config.cost(*config.JUDGE, 1000, 1000) == 0  # a missing price would be None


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

    def fake_docker_run(image, workdir, command, timeout):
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


def test_agent_tests_do_not_decide_the_result(monkeypatch):
    seen = []

    def fake_docker_run(image, workdir, command, timeout):
        seen.extend(sorted(p.name for p in workdir.iterdir()))
        return subprocess.CompletedProcess([], 0, "")

    monkeypatch.setattr(sandbox, "docker_run", fake_docker_run)
    sandbox.run_hidden_tests(
        TASK, {"email_validator.py": "", "test_mine.py": "", "conftest.py": ""}
    )
    assert seen == ["email_validator.py", "test_email_validator.py"]


@pytest.mark.parametrize(
    ("code", "output", "broken"),
    [
        (1, "failed to connect to the docker API at npipe:...", True),
        (125, "docker: Error response from daemon: no such image", True),
        (1, "error during connect: Get http://...: open //./pipe/docker_engine", True),
        (1, "Error response from daemon: Docker Desktop is unable to start", True),
        (1, "1 failed", False),
        (1, "FAILED test_x.py - docker: not a daemon message here", False),
    ],
)
def test_docker_failure_is_not_a_test_failure(monkeypatch, code, output, broken):
    FakeSubprocess(monkeypatch, output, code)
    if broken:
        with pytest.raises(sandbox.DockerError):
            sandbox.docker_run("img", Path("."), "pytest")
    else:
        proc = sandbox.docker_run("img", Path("."), "pytest")
        assert (proc.returncode, proc.stdout) == (code, output)


@pytest.mark.parametrize(
    ("outcome", "up"),
    [
        (subprocess.CompletedProcess([], 0), True),
        (subprocess.CompletedProcess([], 1), False),
        (subprocess.TimeoutExpired("docker", 20), False),  # a hung daemon
        (FileNotFoundError("docker"), False),  # Docker not installed
    ],
)
def test_check_docker(monkeypatch, outcome, up):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    if up:
        sandbox.check_docker()
    else:
        with pytest.raises(sandbox.DockerError, match="Docker is not running"):
            sandbox.check_docker()
    [(args, kwargs)] = calls
    assert args == ["docker", "info"] and kwargs["timeout"] == 20
    assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL  # no pipe to hang on


class FakeSubprocess:
    """Fakes `docker run` (Popen: writes `output`, exits `code`, or never exits if `hang`)
    and `docker kill` (run). Records the commands in `calls`."""

    def __init__(self, monkeypatch, output="", code=0, hang=False):
        self.calls, self.output, self.code, self.hang = [], output, code, hang
        self.killed = False
        monkeypatch.setattr(sandbox.subprocess, "Popen", self.popen)
        monkeypatch.setattr(sandbox.subprocess, "run", self.run)

    def popen(self, args, stdout, **kwargs):
        self.calls.append(args)
        stdout.write(self.output)
        return self

    def wait(self, timeout):
        self.timeout = timeout
        if self.hang:
            raise subprocess.TimeoutExpired("docker", timeout)
        return self.code

    def kill(self):
        self.killed = True

    def run(self, args, **kwargs):
        self.calls.append(args)


def test_container_is_named_limited_and_writes_no_bytecode(monkeypatch):
    fake = FakeSubprocess(monkeypatch, "ok")
    sandbox.docker_run("img", Path("."), "pytest", timeout=10)
    sandbox.docker_run("img", Path("."), "pytest", timeout=10)
    args, other_args = fake.calls
    assert args[args.index("-e") + 1] == "PYTHONDONTWRITEBYTECODE=1"
    assert args[-5:] == ["timeout", "10", "sh", "-c", "pytest"] and fake.timeout == 40
    name = args.index("--name") + 1
    assert args[name] != other_args[name]


def test_hung_container_is_killed(monkeypatch):
    fake = FakeSubprocess(monkeypatch, hang=True)
    with pytest.raises(sandbox.DockerError, match="container timed out"):
        sandbox.docker_run("img", Path("."), "pytest", timeout=10)
    run_args, kill_args = fake.calls
    assert kill_args == ["docker", "kill", run_args[run_args.index("--name") + 1]]
    assert fake.killed  # the docker client too, not just the container


# A fake `docker run` that never finishes and starts a child holding its output open: with a
# pipe for output, Windows would wait for that child even after the timeout.
SLOW_DOCKER = (
    "import subprocess, sys, time;"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)']);"
    "time.sleep(15)"
)


def test_timeout_does_not_wait_for_a_child_holding_the_output(monkeypatch):
    real_popen, clients, kills = subprocess.Popen, [], []

    def slow_docker(args, **kwargs):
        clients.append((args, real_popen([sys.executable, "-c", SLOW_DOCKER], **kwargs)))
        return clients[-1][1]

    monkeypatch.setattr(sandbox.subprocess, "Popen", slow_docker)
    monkeypatch.setattr(sandbox.subprocess, "run", lambda args, **kwargs: kills.append(args))
    monkeypatch.setattr(sandbox, "GRACE", 1)
    start = time.monotonic()
    with pytest.raises(sandbox.DockerError, match="container timed out"):
        sandbox.docker_run("img", Path("."), "pytest", timeout=1)
    assert time.monotonic() - start < 5  # 2 s wait; the child would hold a pipe for 15 s
    [(args, client)] = clients
    assert kills == [["docker", "kill", args[args.index("--name") + 1]]]
    assert client.wait(timeout=5) is not None  # the docker client was killed


def test_undeletable_leftover_does_not_crash_a_run(monkeypatch, tmp_path):
    def locked(*args, **kwargs):
        raise PermissionError("[WinError 5] Access is denied")

    FakeSubprocess(monkeypatch, "1 passed")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))  # pytest deletes what we can't
    with monkeypatch.context() as m:
        m.setattr("os.unlink", locked)
        m.setattr("os.rmdir", locked)
        result = sandbox.run_task(TASK, CopyAgent(TASK.path / "reference"))
    assert result.passed


def test_progress_goes_to_stderr(monkeypatch, tmp_path, capsys):
    FakeSubprocess(monkeypatch, "1 passed")
    run_loop(ScriptedClient({"content": "done"}), "m", tmp_path, "do it", lambda c: "")
    result = sandbox.run_task(TASK, CopyAgent(TASK.path / "reference"))
    score(TASK, result.files)
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert lines[:2] == ["agent turn 1", "running hidden tests"]
    assert re.fullmatch(r"scoring: test run 1/30 \(\d+\.\d s\)", lines[2])
    assert out == ""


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


@needs_docker
def test_score_in_docker(images):
    files = sandbox.read_files(TASK.path / "reference")
    files["email_validator.py"] += "\n\ndef unused():\n    return 1\n"
    scores, _ = score(TASK, files)
    assert (scores["removable_lines"], scores["removable_share"]) == (2, 0.25)
