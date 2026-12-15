import difflib
import json
import os
import re
import sys
from collections import defaultdict

from bloatbench.cache import Cache
from bloatbench.config import PROVIDERS, cost
from bloatbench.providers.client import Client, make_sdk
from bloatbench.runner.sandbox import is_test_file
from bloatbench.scoring.lines import changed_code_lines

SYSTEM = """You review a coding agent's change against the task it was given.
Split the added lines (marked +) into features: a validation rule, a helper, a docstring, \
error handling, logging, a CLI and so on. Every added line belongs to exactly one feature.
A feature is requested if the task asks for it, or the requested behaviour needs it.
Anything else is unrequested, even if it is good practice.

Reply with JSON only, no other text:
{"features": [{"name": "short name", "file": "path", "lines": [[first, last], ...], \
"requested": true}]}
Line numbers are the ones shown at the left of the diff."""


def numbered_diff(starter: dict[str, str], files: dict[str, str]) -> tuple[str, dict]:
    """The agent's change, numbered like the agent's files, and the added non-blank lines.

    Covers the files the agent wrote, without its own test files.
    """
    parts, added = [], {}
    for path, text in sorted(files.items()):
        if is_test_file(path) or text == starter.get(path):
            continue
        lines, number, added[path] = [f"--- {path}"], 0, set()
        for line in difflib.ndiff(starter.get(path, "").split("\n"), text.split("\n")):
            mark, body = line[0], line[2:]
            if mark == "-":
                lines.append(f"     - {body}")
            elif mark in "+ ":  # ndiff's "?" lines are hints, not file lines
                number += 1
                if mark == "+" and body.strip():
                    added[path].add(number)
                lines.append(f"{number:4} {mark} {body}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts), added


def parse_features(reply: str, files: set[str]) -> list[dict]:
    """The judge's features; raises ValueError, KeyError or TypeError if the reply is malformed."""
    features = json.loads(re.sub(r"^```(json)?|```$", "", reply.strip()))["features"]
    for f in features:
        if not isinstance(f["name"], str) or not isinstance(f["requested"], bool):
            raise ValueError(f"bad name or requested in {f}")
        if f["file"] not in files:
            raise ValueError(f"{f['file']!r} is not a file in the diff")
        for first, last in f["lines"]:
            if not (isinstance(first, int) and isinstance(last, int) and 1 <= first <= last):
                raise ValueError(f"bad line range {[first, last]}")
    return features


def scope_check(
    cache: Cache,
    judge: tuple[str, str],
    namespace: str,
    prompt: str,
    starter: dict[str, str],
    files: dict[str, str],
    sdk=None,
) -> tuple[dict[str, float], dict[str, list[int]]]:
    """Ask the judge model which added features the task did not request.

    Returns the scores, and the unrequested line numbers per file; both empty if skipped.
    The scores include judge_cost (USD) when PRICES has the judge model.
    """
    provider, model = judge
    key_env = PROVIDERS[provider]["key_env"]
    if key_env and not os.environ.get(key_env):
        print(f"scope check skipped: {key_env} is not set", file=sys.stderr)
        return {}, {}
    diff, added = numbered_diff(starter, files)
    # A slow judge must not hold up a run for long: it only adds a score.
    client = Client(
        provider, cache, namespace, sdk or make_sdk(provider, timeout=120, max_retries=2)
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Task:\n{prompt}\n\nDiff:\n{diff}"},
    ]
    usd = 0.0
    for _ in range(2):
        print(f"scope check: asking {provider} {model}", file=sys.stderr)
        response = client.chat(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=4000,  # the feature list is short; this caps a runaway reply
            reasoning_effort="low",
        )
        usage = response.get("usage") or {}  # some providers omit usage
        prompt_tokens = usage.get("prompt_tokens", 0)
        # Everything beyond the input is billed as output, including hidden thinking.
        call_cost = cost(
            provider, model, prompt_tokens, usage.get("total_tokens", 0) - prompt_tokens
        )
        usd = None if usd is None or call_cost is None else usd + call_cost
        reply = response["choices"][0]["message"]["content"]
        try:
            features = parse_features(reply or "", set(added))
            break
        except (ValueError, KeyError, TypeError) as e:
            retry = f"That reply was not valid ({e}). Reply with the JSON object only."
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": retry},
            ]
    else:
        print("scope check skipped: the judge's reply was not valid JSON, twice", file=sys.stderr)
        return {}, {}

    unrequested = defaultdict(set)
    for f in features:
        if not f["requested"]:
            for first, last in f["lines"]:
                unrequested[f["file"]] |= added[f["file"]] & set(range(first, last + 1))
    # Counted like line_scores counts agent_lines, so the two can be compared.
    logical = sum(
        bool(rows & unrequested[path])
        for path in unrequested
        for rows in changed_code_lines(starter.get(path, ""), files[path]).values()
    )
    scores = {
        "unrequested_features": sum(not f["requested"] for f in features),
        "unrequested_lines": logical,
    }
    if usd is not None:
        scores["judge_cost"] = usd
    print("scope check: done", file=sys.stderr)
    return scores, {path: sorted(lines) for path, lines in unrequested.items() if lines}
