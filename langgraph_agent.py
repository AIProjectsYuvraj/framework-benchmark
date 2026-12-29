"""The same simple agent as simple_agent.py, built with LangGraph.

Same model, same tools, same behaviour. The difference: instead of writing the loop yourself,
you describe it as a graph and LangGraph runs it.

    START ──► agent ──(model asked for a tool?)── yes ──► tools ──┐
                ▲                               └─ no ──► END     │
                └─────────────────────────────────────────────────┘

Dependencies: pip install anthropic langgraph
(The model is called with the official Anthropic SDK; no LangChain wrappers.)

Run:
    set ANTHROPIC_API_KEY=sk-ant-...        (or: ant auth login)
    python langgraph_agent.py "What is 1200 * 30 * 3000 / 1e6 * 4? Save the answer in a note called cost."
"""

import ast
import operator
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import anthropic
from langchain_core.runnables import (
    RunnableConfig,  # only a type hint; LangGraph needs it to pass config
)
from langgraph.graph import START, StateGraph

MODEL = "claude-opus-5-5"
MAX_TURNS = 10  # safety limit: stop after this many model calls
NOTES_DIR = Path(__file__).parent / "notes"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the calculator for any arithmetic, unit_convert for unit "
    "conversions, get_time when you need the date or time, and the note tools to save, read or "
    "list notes. Answer directly when no tool is needed."
)


# ===================================================================== 1. TOOL FUNCTIONS
# Identical to simple_agent.py (copied verbatim, so the comparison is fair).

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _calc(node: ast.AST) -> float:
    """Evaluate +, -, *, /, ** on numbers only. Never use eval() on model output."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.left), _calc(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")


def calculator(expression: str) -> str:
    result = _calc(ast.parse(expression.replace(",", ""), mode="eval").body)
    return f"{expression} = {result:g}"


def get_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


_UNITS = {"km": "km", "kilometers": "km", "kilometres": "km", "mi": "miles", "mile": "miles",
          "miles": "miles", "kg": "kg", "kilograms": "kg", "lb": "lb", "lbs": "lb", "pounds": "lb",
          "c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "l": "l", "liters": "l",
          "litres": "l", "gal": "gal", "gallon": "gal", "gallons": "gal"}
_CONVERSIONS: dict[tuple[str | None, str | None], Callable[[float], float]] = {
    ("km", "miles"): lambda v: v / 1.609344, ("miles", "km"): lambda v: v * 1.609344,
    ("kg", "lb"): lambda v: v / 0.45359237, ("lb", "kg"): lambda v: v * 0.45359237,
    ("c", "f"): lambda v: v * 9 / 5 + 32, ("f", "c"): lambda v: (v - 32) * 5 / 9,
    ("l", "gal"): lambda v: v / 3.785411784, ("gal", "l"): lambda v: v * 3.785411784,
}


def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
    src, dst = _UNITS.get(from_unit.strip().lower()), _UNITS.get(to_unit.strip().lower())
    if (src, dst) not in _CONVERSIONS:
        raise ValueError(f"cannot convert {from_unit} to {to_unit}; supported: km/miles, kg/lb, C/F, l/gal")
    return f"{value:g} {from_unit} = {_CONVERSIONS[(src, dst)](float(value)):.4g} {to_unit}"


def _note_path(notes_dir: Path, name: str) -> Path:
    safe_name = "".join(c for c in name if c.isalnum() or c in "-_") or "note"  # no paths like ../../
    return notes_dir / f"{safe_name}.txt"


def save_note(name: str, text: str, notes_dir: Path) -> str:
    notes_dir.mkdir(parents=True, exist_ok=True)
    path = _note_path(notes_dir, name)
    path.write_text(text, encoding="utf-8")
    return f"saved note '{path.stem}'"


def read_note(name: str, notes_dir: Path) -> str:
    path = _note_path(notes_dir, name)
    if not path.is_file():
        raise ValueError(f"note '{path.stem}' not found")
    return path.read_text(encoding="utf-8")


def list_notes(notes_dir: Path) -> str:
    names = sorted(p.stem for p in notes_dir.glob("*.txt")) if notes_dir.is_dir() else []
    return ", ".join(names) if names else "no notes"


# ===================================================================== 2. TOOL DEFINITIONS
# What the model is told about each tool: name, what it does, and its arguments (JSON Schema).
# The model never runs anything itself; it can only ask you to run these.

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '1200 * 30 / 4'.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "The expression"}},
            "required": ["expression"],
        },
    },
    {
        "name": "get_time",
        "description": "Get the current local date and time.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "unit_convert",
        "description": "Convert a value between units: km/miles, kg/lb, C/F (temperature), l/gal.",
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "The value to convert"},
                "from_unit": {"type": "string", "description": "e.g. km, miles, kg, lb, C, F, l, gal"},
                "to_unit": {"type": "string", "description": "The target unit"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    {
        "name": "save_note",
        "description": "Save a short text note under a name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Note name, letters and digits only"},
                "text": {"type": "string", "description": "The note's content"},
            },
            "required": ["name", "text"],
        },
    },
    {
        "name": "read_note",
        "description": "Read a saved note by name.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Note name"}},
            "required": ["name"],
        },
    },
    {
        "name": "list_notes",
        "description": "List the names of all saved notes.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# Maps the tool name the model asks for to the Python function that runs it.
TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "calculator": calculator,
    "get_time": get_time,
    "unit_convert": unit_convert,
    "save_note": save_note,
    "read_note": read_note,
    "list_notes": list_notes,
}
NOTE_TOOLS = {"save_note", "read_note", "list_notes"}  # these also get the notes folder


def run_tool(name: str, args: dict, notes_dir: Path) -> tuple[str, bool]:
    """Run one tool. Returns (output, is_error). Errors go back to the model so it can retry."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"unknown tool: {name}", True
    if name in NOTE_TOOLS:
        args = {**args, "notes_dir": notes_dir}
    try:
        return func(**args), False
    except Exception as exc:  # noqa: BLE001 - the model is told about any tool error
        return f"error: {exc}", True


def request_options(model: str) -> dict[str, Any]:
    """Opus and Sonnet: retry a safety refusal on a fallback model. Haiku has no server-side fallback."""
    if model.startswith("claude-haiku"):
        return {}
    return {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


def llm_event(turn: int, latency_ms: float, response: Any) -> dict[str, Any]:
    """What the benchmark records about one model call."""
    usage = response.usage
    return {
        "type": "llm_call",
        "turn": turn,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
        "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        "stop_reason": response.stop_reason,
        "model": getattr(response, "model", ""),
        "fallback": any(
            getattr(i, "type", "") == "fallback_message" for i in (getattr(usage, "iterations", None) or [])
        ),
        "tool_requests": [b.name for b in response.content if b.type == "tool_use"],
    }


# ===================================================================== 3. GRAPH STATE
# What flows between the nodes. In simple_agent.py these were local variables in the loop.


def _append(old: list, new: list) -> list:
    return old + new


class AgentState(TypedDict):
    messages: Annotated[list[dict[str, Any]], _append]  # nodes return new messages; they get appended
    turns: int
    stop_reason: str
    answer: str


# ===================================================================== 4. NODES
# Each node is one step of the old loop. It reads the state and returns what changed.
# Per-run settings (client, model, trace, notes folder) arrive in config["configurable"].


def agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Call the model once (the top of the old loop)."""
    run = config["configurable"]
    turn = state["turns"] + 1
    started = time.perf_counter()
    response = run["client"].beta.messages.create(
        model=run["model"],
        max_tokens=16000,
        system=run["system"],
        tools=run["tools"],
        messages=state["messages"],
        **(request_options(run["model"]) if run["fallback"] else {}),
    )
    run["trace"].append(llm_event(turn, (time.perf_counter() - started) * 1000, response))
    update: dict[str, Any] = {
        "messages": [{"role": "assistant", "content": response.content}],
        "turns": turn,
        "stop_reason": response.stop_reason,
    }
    if response.stop_reason == "refusal":
        update["answer"] = "The model declined this request."
    elif response.stop_reason != "tool_use":
        update["answer"] = "".join(b.text for b in response.content if b.type == "text")
    return update


def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Run every tool the model asked for (the inner for-loop of the old loop)."""
    run = config["configurable"]
    last = state["messages"][-1]
    results = []
    for block in last["content"]:
        if block.type == "tool_use":
            t0, started = time.time(), time.perf_counter()
            output, is_error = run["run_tool"](block.name, block.input, run["notes_dir"])
            run["trace"].append({
                "type": "tool_call", "turn": state["turns"], "name": block.name, "args": block.input,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "is_error": is_error, "output": output[:500], "t0": t0,
            })
            print(f"  [tool] {block.name}({block.input}) -> {output}")
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error}
            )
    return {"messages": [{"role": "user", "content": results}]}


# ===================================================================== 5. ROUTING (the if/else of the old loop)


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    if state["stop_reason"] == "tool_use" and state["turns"] < MAX_TURNS:
        return "tools"
    return "__end__"  # the value of END


# ===================================================================== 6. BUILD THE GRAPH (once)

_compile_started = time.perf_counter()
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_edge("tools", "agent")
graph = builder.compile()
COMPILE_MS = (time.perf_counter() - _compile_started) * 1000  # reported by the benchmark


def run_agent(
    task: str,
    model: str = MODEL,
    client: Any = None,
    trace: list | None = None,
    notes_dir: Path | None = None,
    tools: list[dict[str, Any]] | None = None,  # other tool definitions, with `run` to run them
    run: Any = None,
    system: str = SYSTEM_PROMPT,
    fallback: bool = True,  # False: don't ask for a fallback model (request_diff.py, as the frameworks don't)
) -> str:
    trace = trace if trace is not None else []
    config: RunnableConfig = {
        "configurable": {
            "client": client or anthropic.Anthropic(),  # reads ANTHROPIC_API_KEY (or `ant auth login`)
            "model": model,
            "trace": trace,
            "notes_dir": notes_dir or NOTES_DIR,
            "tools": tools or TOOLS,
            "run_tool": run or run_tool,
            "system": system,
            "fallback": fallback,
        },
        "recursion_limit": 2 * MAX_TURNS + 5,
    }
    start: AgentState = {"messages": [{"role": "user", "content": task}], "turns": 0, "stop_reason": "", "answer": ""}
    final = graph.invoke(start, config)
    if final["answer"]:
        return final["answer"]
    trace.append({"type": "turn_limit", "turns": MAX_TURNS})
    return f"Stopped after {MAX_TURNS} turns without a final answer."


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What time is it, and what is 2 ** 10?"
    print(run_agent(task))
