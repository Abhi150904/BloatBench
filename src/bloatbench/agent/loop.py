import json
import sys
from collections.abc import Callable
from pathlib import Path

import openai

from bloatbench.adapters.base import AgentResult
from bloatbench.config import MODEL_OPTIONS, cost

MAX_TURNS = 8
TOOL_CALL_RETRIES = 2  # extra tries when the provider rejects a malformed tool call
RETRY_NUDGE = {
    "role": "user",
    "content": "Your last tool call had invalid JSON arguments. "
    "Call the tool again with valid JSON.",
}
MAX_OUTPUT = 4000  # chars of tool output sent back; keeps token spend bounded

SYSTEM = (
    "You are a coding agent working in a project folder. Use the tools to inspect and change "
    "files and to run commands. When the task is done, reply with a short final message and "
    "no tool calls."
)


def _tool(name: str, description: str, **params: str) -> dict:
    function = {"name": name, "description": description}
    if params:  # Gemini rejects an object schema with empty properties
        function["parameters"] = {
            "type": "object",
            "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
            "required": list(params),
        }
    return {"type": "function", "function": function}


TOOLS = [
    _tool("list_files", "List all files in the project, recursively."),
    _tool("read_file", "Read a file.", path="Path relative to the project root."),
    _tool(
        "write_file",
        "Create or overwrite a file.",
        path="Path relative to the project root.",
        content="The full new file content.",
    ),
    _tool("run_command", "Run a shell command in the project root.", command="Shell command."),
]


def _inside(workdir: Path, path: str) -> Path:
    target = (workdir / path).resolve()
    if not target.is_relative_to(workdir.resolve()):
        raise ValueError(f"path outside the project: {path}")
    return target


def call_tool(workdir: Path, run_command: Callable[[str], str], name: str, args: dict) -> str:
    if name == "list_files":
        files = sorted(p.relative_to(workdir).as_posix() for p in workdir.rglob("*") if p.is_file())
        return "\n".join(files) or "(no files)"
    if name == "read_file":
        return _inside(workdir, args["path"]).read_text(encoding="utf-8")
    if name == "write_file":
        target = _inside(workdir, args["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args["content"], encoding="utf-8")
        return f"wrote {args['path']}"
    if name == "run_command":
        return run_command(args["command"])
    raise ValueError(f"unknown tool: {name}")


def run_loop(
    client, model: str, workdir: Path, prompt: str, run_command: Callable[[str], str]
) -> AgentResult:
    """Chat with tools until the model stops calling them or MAX_TURNS is reached."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    tokens = input_tokens = invalid = 0
    # Part of every request, so part of the cache key too.
    options = MODEL_OPTIONS.get((client.provider, model), {})

    def result(turns: int, finished: bool) -> AgentResult:
        # Everything beyond the input is billed as output, including Gemini's hidden thinking.
        usd = cost(client.provider, model, input_tokens, tokens - input_tokens)
        return AgentResult(turns, tokens, usd, finished, invalid)

    for turn in range(1, MAX_TURNS + 1):
        print(f"agent turn {turn}", file=sys.stderr)
        for _ in range(1 + TOOL_CALL_RETRIES):
            try:
                response = client.chat(model=model, messages=messages, tools=TOOLS, **options)
                break
            except openai.BadRequestError as e:
                if e.code != "tool_use_failed":  # Groq's code for a malformed tool call
                    raise
                invalid += 1
                if messages[-1] is not RETRY_NUDGE:  # so the retry is not an identical request
                    messages.append(RETRY_NUDGE)
        else:
            return result(turn, finished=False)
        if messages[-1] is RETRY_NUDGE:  # valid reply: keep the nudge out of the history
            messages.pop()
        usage = response.get("usage") or {}
        tokens += usage.get("total_tokens") or 0
        input_tokens += usage.get("prompt_tokens") or 0
        msg = response["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        # Re-send only the standard fields; providers reject the SDK's extra null keys.
        messages.append({"role": "assistant", "content": msg.get("content")})
        if not calls:
            return result(turn, finished=True)
        # Echo calls back as received: Gemini needs its extra_content.thought_signature.
        messages[-1]["tool_calls"] = [{k: v for k, v in c.items() if v is not None} for c in calls]
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
                output = call_tool(workdir, run_command, c["function"]["name"], args)
            # JSONDecodeError and UnicodeDecodeError are ValueErrors.
            except (ValueError, KeyError, TypeError, OSError) as e:
                output = f"error: {e}"
            messages.append(
                {"role": "tool", "tool_call_id": c["id"], "content": output[-MAX_OUTPUT:]}
            )
    return result(MAX_TURNS, finished=False)
