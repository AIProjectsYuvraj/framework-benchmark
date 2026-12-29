"""Check a tool pack before paying for a real run. Free: makes no API calls.

    python check_pack.py packs/shop

1. Loads tools.py and questions.json, and reports mistakes with their line.
2. Runs every example call, and tests the answer checks against the example answers.
3. Shows what the model will see for each tool.
4. Runs a few questions through all five frameworks, with scripted replies instead of Claude.
"""

import contextlib
import io
import json
import logging
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from anthropic import beta_tool

import request_diff
import tool_pack

TIMEOUT_S = 30.0


def _call(function: Any, args: dict[str, Any], timeout: float) -> tuple[str, Exception | None]:
    """Run one tool the way the plain agent does. Returns its text, or the exception it raised."""
    result: dict[str, Any] = {}

    def work() -> None:
        try:
            result["text"] = tool_pack.as_text(beta_tool(function).call(args))
        except Exception as exc:  # noqa: BLE001 - a tool can raise anything
            result["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return "", TimeoutError(f"did not finish within {timeout:g} seconds")
    return result.get("text", ""), result.get("error")


def _passes(question: dict[str, Any], answer: str, trace: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    return request_diff.evaluate_run(question, answer, [t["name"] for t in trace], Path(), None, False, trace)


def check_examples(pack: tool_pack.Pack, timeout: float = TIMEOUT_S) -> list[str]:
    """Run every example call and test every answer check. Returns the problems found."""
    problems: list[str] = []
    tools_file = pack.folder / "tools.py"
    for n, q in enumerate(pack.questions, 1):
        at = f"question {n}"
        print(f"\n{at}: {q['text']}")
        functions = {f.__name__: f for f in tool_pack._public_functions(tool_pack._load_module(tools_file))}
        trace = []
        for call in q["example"]["calls"]:
            shown = f"{call['tool']}({', '.join(f'{k}={v!r}' for k, v in call['args'].items())})"
            text, error = _call(functions[call["tool"]], call["args"], timeout)
            print(f"  {shown} -> {f'{type(error).__name__}: {error}' if error else text[:200]}")
            trace.append({"type": "tool_call", "name": call["tool"], "args": call["args"], "is_error": error is not None})
            if error and ("raises" not in call or isinstance(error, TimeoutError)):
                problems.append(f"{at}: {shown} failed at {tool_pack.where(error, tools_file)}: {type(error).__name__}: {error}")
            elif error and str(call["raises"]) not in str(error):
                problems.append(f"{at}: {shown} should raise an error containing {call['raises']!r}, but raised: {error}")
            elif not error and "raises" in call:
                problems.append(f"{at}: {shown} should raise an error containing {call['raises']!r}, but returned: {text[:200]}")
            elif not error and str(call.get("returns", "")) not in text:
                problems.append(f"{at}: {shown} should return something containing {str(call['returns'])!r}, but returned: {text[:200]}")
        ok, lines = _passes(q, q["example"]["answer"], trace)
        if not ok:
            problems.append(f"{at}: the example answer does not pass its own checks: "
                            + "; ".join(line for line in lines if line.startswith("FAIL")))
        elif _passes(q, "", [])[0]:
            problems.append(f"{at}: an empty answer passes the checks, so they prove nothing")
        elif _passes(q, q["text"], [])[0]:
            problems.append(f"{at}: just repeating the question passes the checks, so they prove nothing")
    return problems


def _enough_questions(pack: tool_pack.Pack) -> list[dict[str, Any]]:
    """The fewest questions, roughly, that use every tested tool, plus one where a tool raises an error."""
    left = {t for q in pack.questions for t in q["expected_tools"]}
    chosen: list[dict[str, Any]] = []
    while left:
        best = max(pack.questions, key=lambda q: len(left & set(q["expected_tools"])))
        chosen.append(best)
        left -= set(best["expected_tools"])
    raising = [q for q in pack.questions if any("raises" in c for c in q["example"]["calls"])]
    if raising and not any(q in chosen for q in raising):
        chosen.append(raising[0])
    return chosen or pack.questions[:1]


def dry_run(pack: tool_pack.Pack, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run questions through all five frameworks. The local proxy replies with each question's example."""
    request_diff.set_pack(pack)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    old_port, request_diff.PORT = request_diff.PORT, port
    server = uvicorn.Server(uvicorn.Config(request_diff.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("the local proxy did not start")
        return [request_diff.run_one(fw, q, "claude-haiku-5-5", fake=True) for q in questions for fw in request_diff.FRAMEWORKS]
    finally:
        server.should_exit = True
        thread.join(10)
        request_diff.PORT = old_port


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    try:
        pack = tool_pack.load_pack(sys.argv[1])
    except tool_pack.PackError as exc:
        print("\n".join(f"PROBLEM  {p}" for p in exc.problems))
        sys.exit(1)
    print(f"1. Loaded {pack.name}: {len(pack.definitions)} tools, {len(pack.questions)} questions")
    for warning in pack.warnings:
        print(f"WARNING  {warning}")

    print("\n2. Running the example calls")
    problems = check_examples(pack)
    if problems:
        print("\n" + "\n".join(f"PROBLEM  {p}" for p in problems))
        sys.exit(1)

    print("\n3. What the model will see")
    for definition in pack.definitions:
        print(json.dumps(definition, indent=2, ensure_ascii=False))

    questions = _enough_questions(pack)
    print(f"\n4. Dry run: {len(questions)} questions in {len(request_diff.FRAMEWORKS)} frameworks")
    logging.disable(logging.CRITICAL)  # frameworks log a long trace for every tool error; the summary below is enough
    with contextlib.redirect_stdout(io.StringIO()):  # hide the agents' own output
        runs = dry_run(pack, questions)
    logging.disable(logging.NOTSET)
    broken = False
    for run in runs:
        problem = request_diff.failure(run)
        label = f"{request_diff.FRAMEWORKS[run['framework']]['label']}, question {run['query_id'] - tool_pack.FIRST_ID + 1}"
        if problem is None:
            print(f"  ok       {label}")
        elif problem["kind"] in ("tool", "cut off"):
            print(f"  NOTE     {label}: {problem['detail']}")
        else:
            broken = True
            print(f"  PROBLEM  {label}: {problem['detail']}")
    if broken:
        sys.exit(1)
    print(f"\nReady. Start it with:  python request_diff.py --pack {sys.argv[1]}")


if __name__ == "__main__":
    main()
