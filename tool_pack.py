"""Tool packs: your own tools and questions, for request_diff.py.

A pack is a folder with two files:
    tools.py         ordinary Python functions; every public one becomes a tool
    questions.json   questions, each with answer checks and one worked example

See packs/shop for a small one to copy. Test a pack for free with:  python check_pack.py packs/shop
Loading a pack runs its tools.py on this computer, so only load packs you trust.
"""

import functools
import importlib.util
import inspect
import json
import re
import sys
import time
import traceback
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from anthropic import beta_tool

DEFAULT_PROMPT = "You are a helpful assistant. Use the tools when they help. Answer directly when no tool is needed."
FIRST_ID = 201  # the built-in questions use 1-30 and 101-105

# Checks a pack may use, with the fields each one needs. Checks on saved notes only work with the built-in tools.
CHECK_FIELDS: dict[str, list[str]] = {
    "contains_number": ["value", "tolerance"], "contains_text": ["any"], "regex": ["pattern"],
    "tool_called": ["tool"], "no_tool": [], "no_crash": [], "not_truncated": [], "min_words": ["value"],
}


class PackError(Exception):
    """The pack cannot be used. `problems` lists everything found, one line each."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass
class Toolkit:
    """The tools for one run."""

    system_prompt: str
    definitions: list[dict[str, Any]]                                  # what the plain loop and LangGraph agents send
    functions: Callable[[Any, list, bool], list[Callable[..., str]]]   # what the other frameworks are given
    run: Callable[[str, dict, Any], tuple[str, bool]]                  # (name, args, notes folder) -> (text, is_error)


@dataclass
class Pack:
    name: str
    folder: Path
    system_prompt: str
    definitions: list[dict[str, Any]]
    questions: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)

    def toolkit(self) -> Toolkit:
        """Loads tools.py again, so every run starts with fresh data."""
        functions = _public_functions(_load_module(self.folder / "tools.py"))
        tools = {f.__name__: beta_tool(f) for f in functions}

        def run(name: str, args: dict, _notes_dir: Any) -> tuple[str, bool]:
            if name not in tools:
                return f"unknown tool: {name}", True
            try:
                return as_text(tools[name].call(args)), False
            except Exception as exc:  # noqa: BLE001 - the plain agents tell the model about any tool error
                return f"error: {exc}", True

        return Toolkit(self.system_prompt, self.definitions,
                       lambda _notes_dir, trace, raise_errors: [_recorded(f, trace, raise_errors) for f in functions], run)


def as_text(value: Any) -> str:
    """Tool results become text here, so every framework passes on the same characters."""
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _recorded(function: Callable[..., Any], trace: list[dict[str, Any]], raise_errors: bool) -> Callable[..., str]:
    """The same function for a framework to use: same name, docstring and parameters, but it records every call."""
    hints = {**typing.get_type_hints(function), "return": str}
    signature = inspect.signature(function)

    @functools.wraps(function)
    def tool(*args: Any, **kwargs: Any) -> str:
        t0, started = time.time(), time.perf_counter()
        given = kwargs
        error: Exception | None = None
        try:
            given = dict(signature.bind(*args, **kwargs).arguments)
            output = as_text(function(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - a tool can raise anything
            error = exc
            output = f"{type(exc).__name__}: {exc}" if raise_errors else f"error: {exc}"
        trace.append({"type": "tool_call", "name": function.__name__, "args": given, "is_error": error is not None,
                      "raised": raise_errors and error is not None, "t0": t0,
                      "duration_ms": round((time.perf_counter() - started) * 1000, 3), "output": output[:500]})
        if error is not None and raise_errors:
            raise error
        return output

    tool.__annotations__ = hints
    tool.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[p.replace(annotation=hints[p.name]) for p in signature.parameters.values()], return_annotation=str)
    return tool


# ===================================================================== loading


def where(exc: BaseException, path: Path) -> str:
    """'tools.py:12' for the line of `path` that an error came from."""
    if isinstance(exc, SyntaxError) and exc.lineno:
        return f"{path.name}:{exc.lineno}"
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == str(path)]
    return f"{path.name}:{lines[-1]}" if lines else path.name


def _load_module(path: Path) -> ModuleType:
    name = "tool_pack_tools"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses and type hints look their module up here
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))  # at the end, so a helper file cannot replace an installed package
    spec.loader.exec_module(module)
    return module


def _public_functions(module: ModuleType) -> list[Callable[..., Any]]:
    """Functions written in the file itself, in order. Imported ones and _private ones are not tools."""
    return [f for name, f in vars(module).items()
            if inspect.isfunction(f) and f.__module__ == module.__name__ and not name.startswith("_")]


def _check_function(function: Callable[..., Any], warnings: list[str]) -> tuple[list[str], dict[str, Any] | None]:
    """Problems with one tool, and the definition the model will see."""
    at = f"tools.py:{function.__code__.co_firstlineno}: {function.__name__}"
    problems = []
    if inspect.iscoroutinefunction(function) or inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function):
        problems.append(f"{at} is async or uses yield; use an ordinary function that returns its result")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", function.__name__):
        problems.append(f"{at}: tool names may only use letters, digits and _, up to 64 characters")
    if not (function.__doc__ or "").strip():
        problems.append(f"{at} has no docstring; the model needs one to know what the tool does")
    for p in inspect.signature(function).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY):
            problems.append(f"{at}: parameter {p} is not supported; use ordinary named parameters")
        elif p.annotation is p.empty:
            problems.append(f"{at}: parameter {p.name} has no type hint, e.g. {p.name}: str")
    if problems:
        return problems, None
    try:
        definition: dict[str, Any] = {**beta_tool(function).to_dict()}
    except Exception as exc:  # noqa: BLE001 - any failure here is a problem to report
        return [f"{at}: cannot describe this tool to the model: {type(exc).__name__}: {exc}"], None
    schemas: dict[str, Any] = definition["input_schema"].get("properties", {})  # type: ignore[assignment]
    for name, schema in schemas.items():
        if not schema.get("description"):
            warnings.append(f"{at}: parameter {name} is not described; add it under 'Args:' in the docstring")
    return [], definition


def _check_question(q: Any, n: int, tools: set[str]) -> list[str]:
    at = f"questions.json: question {n}"
    if not isinstance(q, dict):
        return [f"{at} is not an object"]
    problems = [f'{at}: "{key}" is missing' for key in ("text", "expected") if not isinstance(q.get(key), str) or not q[key].strip()]
    checks = q.get("checks")
    if not isinstance(checks, list) or not checks:
        problems.append(f'{at}: "checks" needs at least one check')
        checks = []
    for c in checks:
        kind = c.get("type") if isinstance(c, dict) else c
        if not isinstance(c, dict) or kind not in CHECK_FIELDS:
            problems.append(f"{at}: unknown check {kind!r}; use one of {', '.join(CHECK_FIELDS)}")
            continue
        problems += [f'{at}: check {kind} needs "{key}"' for key in CHECK_FIELDS[kind] if key not in c]
        problems += [f'{at}: check {kind}: "{key}" must be a number' for key in ("value", "tolerance")
                     if key in c and (isinstance(c[key], bool) or not isinstance(c[key], int | float))]
        if kind == "contains_text" and not (isinstance(c.get("any"), list) and c["any"] and all(isinstance(t, str) for t in c["any"])):
            problems.append(f'{at}: check contains_text: "any" must be a list of texts')
        if kind == "tool_called" and "tool" in c and c["tool"] not in tools:
            problems.append(f"{at}: check tool_called: there is no tool called {c['tool']!r}")
        if kind == "tool_called" and not isinstance(c.get("args", {}), dict):
            problems.append(f'{at}: check tool_called: "args" must be an object')
        if kind == "regex" and "pattern" in c:
            try:
                re.compile(c["pattern"])
            except (re.error, TypeError) as exc:
                problems.append(f'{at}: check regex: bad "pattern": {exc}')
    example = q.get("example")
    if not isinstance(example, dict) or not isinstance(example.get("calls"), list) or not isinstance(example.get("answer"), str):
        problems.append(f'{at}: "example" is missing or incomplete; it needs "calls" (a list) and "answer" (a text)')
        return problems
    for call in example["calls"]:
        if not isinstance(call, dict) or not isinstance(call.get("args"), dict) or "tool" not in call:
            problems.append(f'{at}: every example call needs "tool" and "args"')
        elif call["tool"] not in tools:
            problems.append(f"{at}: the example calls {call['tool']!r}, but there is no such tool")
    return problems


def load_pack(folder: str | Path) -> Pack:
    """Read and check a pack without calling its tools. Raises PackError listing every problem found."""
    folder = Path(folder).resolve()
    tools_file, questions_file = folder / "tools.py", folder / "questions.json"
    missing = [f"{p.name} is missing from {folder}" for p in (tools_file, questions_file) if not p.is_file()]
    if missing:
        raise PackError(missing)

    try:
        module = _load_module(tools_file)
    except Exception as exc:
        raise PackError([f"{where(exc, tools_file)}: {type(exc).__name__}: {exc}"]) from exc
    problems: list[str] = []
    warnings: list[str] = []
    definitions = []
    functions = _public_functions(module)
    if not functions:
        problems.append("tools.py has no tools: write at least one function whose name does not start with _")
    for function in functions:
        found, definition = _check_function(function, warnings)
        problems += found
        if definition:
            definitions.append(definition)
    prompt = getattr(module, "SYSTEM_PROMPT", DEFAULT_PROMPT)
    if not isinstance(prompt, str) or not prompt.strip():
        problems.append("tools.py: SYSTEM_PROMPT must be a text")

    try:
        questions = json.loads(questions_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PackError([*problems, f"questions.json:{exc.lineno}: not valid JSON: {exc.msg}"]) from exc
    if not isinstance(questions, list) or not questions:
        raise PackError([*problems, "questions.json must be a list with at least one question"])
    names = {f.__name__ for f in functions}
    for n, q in enumerate(questions, 1):
        problems += _check_question(q, n, names)
    if problems:
        raise PackError(problems)

    ready = []
    for n, q in enumerate(questions):
        used = [c["tool"] for c in q["example"]["calls"]]
        # By default a tool's exception reaches the framework, as it would in a real app.
        ready.append({"raise_tool_errors": True, **q, "id": FIRST_ID + n, "pack": folder.name,
                      "expected_tools": list(dict.fromkeys(used))})
    never = sorted(names - {t for q in ready for t in q["expected_tools"]})
    warnings += [f"no example uses the tool {name}, so it has not been tested" for name in never]
    return Pack(folder.name, folder, prompt, definitions, ready, warnings)
