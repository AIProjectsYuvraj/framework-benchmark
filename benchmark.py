"""Benchmark: plain-loop agent vs LangGraph agent, on the same queries, model and tools.

    pip install anthropic langgraph fastapi uvicorn
    set ANTHROPIC_API_KEY=sk-ant-...        (or: ant auth login)
    python benchmark.py                     then open http://127.0.0.1:8001

    python benchmark.py --fake              dry runs by default (scripted fake model, no API calls, free)

Each query runs `repeats` times per agent. For every query and repeat, both agents run at the same
moment in two threads, so they see the same network conditions. Results are saved in results/.
"""

import argparse
import csv
import io
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from urllib.parse import urlsplit

import anthropic
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import langgraph_agent
import simple_agent

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
FIXTURES = HERE / "fixtures" / "notes"
QUERIES: list[dict[str, Any]] = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))

AGENTS: dict[str, dict[str, Any]] = {
    "plain": {"label": "Plain loop", "framework": "Hand-written while loop (Anthropic SDK only)",
              "module": simple_agent, "file": "simple_agent.py"},
    "langgraph": {"label": "LangGraph", "framework": "LangGraph StateGraph (agent ⇄ tools)",
                  "module": langgraph_agent, "file": "langgraph_agent.py"},
}

# $ per million tokens. Cache writes cost 1.25x input, as published for the 5-minute cache.
MODELS: dict[str, dict[str, Any]] = {
    "claude-opus-5-5": {"label": "Claude Opus 5.5", "input": 4.00, "output": 20.00,
                        "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"label": "Claude Sonnet 5.5", "input": 2.00, "output": 10.00,
                          "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"label": "Claude Haiku 5.5", "input": 0.10, "output": 0.50,
                         "cache_read": 0.01, "cache_write": 0.125},
}

GRACEFUL_PHRASES = ["not found", "doesn't exist", "does not exist", "no note", "couldn't find",
                    "could not find", "unable to find", "isn't a note", "no such note", "wasn't found"]


# ===================================================================== fairness + one-time metrics


def _import_ms(module: str) -> float | None:
    """Import time in a fresh process, so one module's imports don't speed up the other's."""
    code = f"import time; t = time.perf_counter(); import {module}; print((time.perf_counter() - t) * 1000)"
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=120, check=True)
        return round(float(out.stdout.strip().splitlines()[-1]), 1)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


FAIRNESS = {
    "tools_identical": simple_agent.TOOLS == langgraph_agent.TOOLS,
    "prompt_identical": simple_agent.SYSTEM_PROMPT == langgraph_agent.SYSTEM_PROMPT,
    "max_turns_identical": simple_agent.MAX_TURNS == langgraph_agent.MAX_TURNS,
}
ONE_TIME: dict[str, Any] = {}


def measure_one_time() -> None:
    ONE_TIME["plain_import_ms"] = _import_ms("simple_agent")
    ONE_TIME["langgraph_import_ms"] = _import_ms("langgraph_agent")
    ONE_TIME["langgraph_compile_ms"] = round(langgraph_agent.COMPILE_MS, 2)


# ===================================================================== fake model (dry runs)

# {today}, {weekday} and {days_until:YYYY-MM-DD} are filled in when used, in checks and in dry-run scripts.
_TEMPLATE = re.compile(r"\{(today|weekday|days_until:\d{4}-\d{2}-\d{2})\}")


def fill(value: Any, now: datetime | None = None) -> Any:
    """Replace date templates in a string. Anything else is returned unchanged."""
    if not isinstance(value, str):
        return value
    now = now or datetime.now()

    def one(match: re.Match[str]) -> str:
        key, _, arg = match[1].partition(":")
        if key == "today":
            return now.strftime("%Y-%m-%d")
        if key == "weekday":
            return now.strftime("%A")
        return str((datetime.strptime(arg, "%Y-%m-%d").date() - now.date()).days)

    return _TEMPLATE.sub(one, value)


# One worked solution per query: the tool calls of each turn, then the final answer.
FAKE_SCRIPTS: dict[int, tuple[list[list[tuple[str, dict]]], str]] = {
    1: ([[("read_note", {"name": "trip"})],
          [("unit_convert", {"value": 185, "from_unit": "miles", "to_unit": "km"})],
          [("calculator", {"expression": "310 + 297.7 + 240"})]],
        "The whole trip is about 847.7 km."),
    2: ([[("read_note", {"name": "trip"})],
          [("unit_convert", {"value": 185, "from_unit": "miles", "to_unit": "km"})],
          [("calculator", {"expression": "(310 + 297.7 + 240) * 7.2 / 100"})],
          [("unit_convert", {"value": 61.0344, "from_unit": "l", "to_unit": "gal"})],
          [("calculator", {"expression": "16.12 * 3.60"})]],
        "The fuel will cost about $58.03."),
    3: ([[("read_note", {"name": "gym"})],
          [("unit_convert", {"value": 185, "from_unit": "lb", "to_unit": "kg"}),
           ("unit_convert", {"value": 315, "from_unit": "lb", "to_unit": "kg"})],
          [("calculator", {"expression": "83.91 + 110 + 142.9"})],
          [("save_note", {"name": "total", "text": "336.8"})]],
        "Your total is 336.8 kg, saved in 'total'."),
    4: ([[("read_note", {"name": "gym"})],
          [("unit_convert", {"value": 315, "from_unit": "lb", "to_unit": "kg"})],
          [("calculator", {"expression": "142.9 / 82"})]],
        "You deadlift 1.74 times your body weight."),
    5: ([[("read_note", {"name": "invoices"})],
          [("calculator", {"expression": "480 + 2310 + 760"})],
          [("save_note", {"name": "owed", "text": "3550"})]],
        "Your unpaid invoices add up to 3,550."),
    6: ([[("read_note", {"name": "invoices"}),
           ("read_note", {"name": "budget"})],
          [("calculator", {"expression": "(480 + 2310 + 760) * 1.03 - 2000"})]],
        "It exceeds your budget by 1,656.50."),
    7: ([[("read_note", {"name": "accounts"})],
          [("read_note", {"name": "ledger"})],
          [("calculator", {"expression": "5400 - 1275 - 640 - 88 + 950"})]],
        "Your current balance is $4,347."),
    8: ([[("read_note", {"name": "accounts"})],
          [("read_note", {"name": "ledger"})],
          [("read_note", {"name": "rates"})],
          [("calculator", {"expression": "(5400 - 1275 - 640 - 88 + 950) / 1.08"})]],
        "Your current balance is 4,025 EUR."),
    9: ([[("read_note", {"name": "recipe"})],
          [("calculator", {"expression": "0.5 / 4 * 10"})],
          [("unit_convert", {"value": 1.25, "from_unit": "kg", "to_unit": "lb"})]],
        "You need about 2.76 lb of flour."),
    10: ([[("read_note", {"name": "recipe"})],
          [("calculator", {"expression": "1.2 / 4 * 6"})],
          [("unit_convert", {"value": 1.8, "from_unit": "l", "to_unit": "gal"}),
           ("unit_convert", {"value": 350, "from_unit": "F", "to_unit": "C"})]],
        "You need 0.476 gallons of milk; set the oven to 176.7 C."),
    11: ([[("read_note", {"name": "weather"})],
          [("unit_convert", {"value": 41, "from_unit": "F", "to_unit": "C"}),
           ("unit_convert", {"value": 50, "from_unit": "F", "to_unit": "C"}),
           ("unit_convert", {"value": 59, "from_unit": "F", "to_unit": "C"})],
          [("calculator", {"expression": "(5 + 5 + 10 + 12 + 15) / 5"})]],
        "The average is 9.4 C."),
    12: ([[("read_note", {"name": "weather"})],
          [("unit_convert", {"value": 41, "from_unit": "F", "to_unit": "C"}),
           ("unit_convert", {"value": 50, "from_unit": "F", "to_unit": "C"}),
           ("unit_convert", {"value": 59, "from_unit": "F", "to_unit": "C"})],
          [("save_note", {"name": "coldest", "text": "Mon, Tue"})]],
        "Mon and Tue tie as the coldest at 5 C."),
    13: ([[("list_notes", {})],
          [("read_note", {"name": "budget"}),
           ("read_note", {"name": "gym"}),
           ("read_note", {"name": "invoices"}),
           ("read_note", {"name": "ledger"}),
           ("read_note", {"name": "project"}),
           ("read_note", {"name": "rates"}),
           ("read_note", {"name": "recipe"}),
           ("read_note", {"name": "shopping"}),
           ("read_note", {"name": "accounts"}),
           ("read_note", {"name": "trip"}),
           ("read_note", {"name": "weather"})],
          [("save_note", {"name": "kgnotes", "text": "gym, recipe"})]],
        "Two notes contain a kg value: gym and recipe."),
    14: ([[("read_note", {"name": "project"}),
           ("get_time", {})]],
        "There are {days_until:2030-06-30} days left."),
    15: ([[("read_note", {"name": "project"})],
          [("calculator", {"expression": "4 * 30 * 85 * 9 * (1 - 0.125)"})]],
        "Nine weeks cost $80,325 after the discount."),
    16: ([[("calculator", {"expression": "123456 * 789"})],
          [("calculator", {"expression": "123000 * 789"}),
           ("calculator", {"expression": "456 * 789"})]],
        "123456 * 789 = 97,406,784."),
    17: ([[("read_note", {"name": "budget"})],
          [("calculator", {"expression": "2000 * (1 + 0.045 / 12) ** 84"})]],
        "It is worth about 2,738.90."),
    18: ([[("read_note", {"name": "invoices"}),
           ("read_note", {"name": "budget"})],
          [("calculator", {"expression": "480 + 2310 + 760"})],
          [("save_note", {"name": "status", "text": "over"})]],
        "3,550 is above 2,000, so I saved 'over'."),
    19: ([[("read_note", {"name": "salary"})],
          [("read_note", {"name": "budget"})],
          [("calculator", {"expression": "2000 * 2 * 0.22"})]],
        "There is no salary note, so I used 4,000: the tax is 880."),
    20: ([[("read_note", {"name": "trip"})],
          [("calculator", {"expression": "310 / 1.852"})]],
        "Day 1 is about 167.4 nautical miles."),
    21: ([[("unit_convert", {"value": -40, "from_unit": "C", "to_unit": "F"})],
          [("save_note", {"name": "same", "text": "-40"})]],
        "Both scales read -40, saved in 'same'."),
    22: ([[("read_note", {"name": "shopping"})],
          [("save_note", {"name": "shopping", "text": "milk, eggs, bread, butter, cheese"})]],
        "I added butter and cheese."),
    23: ([[("read_note", {"name": "invoices"})],
          [("save_note", {"name": "invoices", "text": "INV-01: 1250 (paid)\nINV-02: 480 (unpaid)\nINV-03: 2310 (paid)\nINV-04: 95 (paid)\nINV-05: 760 (unpaid)\n"})],
          [("calculator", {"expression": "480 + 760"})]],
        "Updated. The new unpaid total is 1,240."),
    24: ([[("read_note", {"name": "budget"}),
           ("read_note", {"name": "shopping"})],
          [("save_note", {"name": "budget", "text": "milk, eggs, bread"}),
           ("save_note", {"name": "shopping", "text": "Monthly budget: 2000"})]],
        "The two notes are swapped."),
    25: ([[("unit_convert", {"value": 10, "from_unit": "km", "to_unit": "miles"})],
          [("calculator", {"expression": "52 / 6.214"})],
          [("save_note", {"name": "pace", "text": "8.37"})]],
        "Your pace was 8.37 minutes per mile."),
    26: ([[("read_note", {"name": "trip"})],
          [("unit_convert", {"value": 15, "from_unit": "gal", "to_unit": "l"}),
           ("unit_convert", {"value": 185, "from_unit": "miles", "to_unit": "km"})],
          [("calculator", {"expression": "56.78 / 7.2 * 100"}),
           ("calculator", {"expression": "310 + 297.7 + 240"})],
          [("save_note", {"name": "enough", "text": "no"})]],
        "One tank lasts 788.6 km; the trip is 847.7 km, so I saved 'no'."),
    27: ([[("get_time", {})],
          [("save_note", {"name": "today", "text": "{weekday}"})]],
        "Today is {weekday}."),
    28: ([[("read_note", {"name": "project"})],
          [("calculator", {"expression": "4 * 365 + 1 + 120"})]],
        "There are 1,581 days between them."),
    29: ([[("read_note", {"name": "gym"})],
          [("calculator", {"expression": "71 * 0.0254"})],
          [("calculator", {"expression": "82 / 1.8034 ** 2"})]],
        "Your BMI is about 25.2."),
    30: ([[("read_note", {"name": "ledger"}),
           ("read_note", {"name": "invoices"}),
           ("read_note", {"name": "budget"}),
           ("read_note", {"name": "rates"})],
          [("calculator", {"expression": "5400 - 1275 - 640 - 88 + 950"}),
           ("calculator", {"expression": "480 + 2310 + 760"})],
          [("calculator", {"expression": "(4347 + 3550 - 3 * 2000) / 1.27"})],
          [("save_note", {"name": "net", "text": "1493.70"})]],
        "The result is 1,493.70 GBP, saved in 'net'."),
}


class FakeClient:
    """Stands in for anthropic.Anthropic(): scripted tool calls, random latency and token counts."""

    def __init__(self) -> None:
        self.beta = NS(messages=self)
        self.rng = random.Random()
        self.detours: dict[int, bool] = {}  # per run (keyed by the run's first message)

    def create(self, *, model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        task = messages[0]["content"]
        query = next(q for q in QUERIES if q["text"] == task)
        steps, final = FAKE_SCRIPTS[query["id"]]
        detour = self.detours.setdefault(id(messages[0]), self.rng.random() < 0.15)
        if detour and steps:  # sometimes take a detour, as a real model might
            steps = [[("list_notes", {})], *steps]
        step = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], list))
        time.sleep(self.rng.uniform(0.15, 0.6))
        usage = NS(input_tokens=900 + 180 * len(messages) + self.rng.randint(0, 60),
                   output_tokens=self.rng.randint(40, 160), cache_read_input_tokens=0,
                   cache_creation_input_tokens=0, iterations=None)
        if step < len(steps):
            blocks = [NS(type="tool_use", id=f"fake_{uuid.uuid4().hex[:8]}", name=n,
                         input={k: fill(v) for k, v in a.items()}) for n, a in steps[step]]
            return NS(content=blocks, stop_reason="tool_use", model=f"{model} (fake)", usage=usage)
        return NS(content=[NS(type="text", text=fill(final))], stop_reason="end_turn", model=f"{model} (fake)", usage=usage)


# ===================================================================== checking answers


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "").replace("\u2212", "-"))]


def evaluate(query: dict[str, Any], answer: str, tools_used: list[str], notes_dir: Path) -> tuple[bool, list[str]]:
    """Apply every check in the query. Returns (all passed, one line per check)."""
    results = []
    lower = answer.lower().replace("\u2019", "'")  # models often write typographic apostrophes
    for check in query["checks"]:
        kind = check["type"]
        if kind == "contains_number":
            value = float(fill(check["value"]))
            ok = any(abs(n - value) <= check["tolerance"] for n in _numbers(answer))
            ok = ok or any(t in lower for t in check.get("or_text", []))
            desc = f"answer contains {value:.12g} (±{check['tolerance']:g})"
        elif kind == "contains_text":
            ok = any(t in lower for t in check["any"])
            desc = f"answer mentions {' / '.join(check['any'])}"
        elif kind == "regex":
            ok = re.search(check["pattern"], answer, flags=re.IGNORECASE) is not None
            desc = "answer contains a date"
        elif kind == "no_tool":
            ok = not tools_used
            desc = "no tool was used"
        elif kind == "note_written":
            path = notes_dir / f"{check['name']}.txt"
            text = fill(check["contains"])
            ok = path.is_file() and text in path.read_text(encoding="utf-8")
            desc = f"note '{check['name']}' saved with '{text}'"
        elif kind == "note_number":  # the note holds this number and no other
            path = notes_dir / f"{check['name']}.txt"
            saved = _numbers(path.read_text(encoding="utf-8")) if path.is_file() else []
            ok = len(saved) == 1 and abs(saved[0] - check["value"]) <= check["tolerance"]
            desc = f"note '{check['name']}' holds only {check['value']:.12g} (±{check['tolerance']:g})"
        elif kind == "note_lacks":
            path = notes_dir / f"{check['name']}.txt"
            ok = path.is_file() and not any(t.lower() in path.read_text(encoding="utf-8").lower() for t in check["any"])
            desc = f"note '{check['name']}' saved without {' / '.join(check['any'])}"
        elif kind == "graceful_error":
            ok = any(p in lower for p in GRACEFUL_PHRASES)
            desc = "answer says the note was not found"
        else:
            ok, desc = False, f"unknown check {kind}"
        results.append(f"{'PASS' if ok else 'FAIL'}: {desc}")
    return all(r.startswith("PASS") for r in results), results


# ===================================================================== one run


def cost_usd(model: str, inp: int, out: int, cache_read: int, cache_write: int) -> float:
    p = MODELS[model]
    return (inp * p["input"] + out * p["output"] + cache_read * p["cache_read"] + cache_write * p["cache_write"]) / 1e6


def run_one(agent: str, query: dict[str, Any], repeat: int, model: str, client: Any) -> dict[str, Any]:
    notes_dir = Path(tempfile.mkdtemp(prefix=f"bench_{agent}_"))
    shutil.copytree(FIXTURES, notes_dir, dirs_exist_ok=True)
    trace: list[dict[str, Any]] = []
    error = None
    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    try:
        answer = AGENTS[agent]["module"].run_agent(
            query["text"], model=model, client=client, trace=trace, notes_dir=notes_dir
        )
    except Exception as exc:  # noqa: BLE001 - an API error must not stop the experiment
        answer, error = "", f"{type(exc).__name__}: {exc}"[:500]
    wall_ms = (time.perf_counter() - t0) * 1000

    llm = [e for e in trace if e["type"] == "llm_call"]
    tools = [e for e in trace if e["type"] == "tool_call"]
    tools_used = [t["name"] for t in tools]
    tool_counts: dict[str, int] = {}
    for name in tools_used:
        tool_counts[name] = tool_counts.get(name, 0) + 1
    llm_ms = sum(e["latency_ms"] for e in llm)
    tool_ms = sum(t["duration_ms"] for t in tools)
    tokens = {k: sum(e[k] for e in llm) for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")}
    correct, check_lines = (False, ["run failed"]) if error else evaluate(query, answer, tools_used, notes_dir)
    shutil.rmtree(notes_dir, ignore_errors=True)

    expected, used = set(query["expected_tools"]), set(tools_used)
    return {
        "agent": agent,
        "query_id": query["id"],
        "repeat": repeat,
        "started_at": started_at,
        "model": model,
        "served_by": sorted({e["model"] for e in llm if e["model"]}),
        "fallback": any(e["fallback"] for e in llm),
        "wall_ms": round(wall_ms, 1),
        "llm_calls": len(llm),
        "llm_ms": round(llm_ms, 1),
        "llm_min_ms": round(min((e["latency_ms"] for e in llm), default=0), 1),
        "llm_max_ms": round(max((e["latency_ms"] for e in llm), default=0), 1),
        "tool_calls": len(tools),
        "tool_counts": tool_counts,
        "tool_ms": round(tool_ms, 3),
        "tool_errors": sum(1 for t in tools if t["is_error"]),
        "overhead_ms": round(wall_ms - llm_ms - tool_ms, 2),
        **tokens,
        "total_tokens": tokens["input_tokens"] + tokens["output_tokens"],
        "cost_usd": round(cost_usd(model, *tokens.values()), 6),
        "stop_reason": llm[-1]["stop_reason"] if llm else None,
        "hit_turn_limit": any(e["type"] == "turn_limit" for e in trace),
        "tools_expected": sorted(expected),
        "tools_used": tools_used,
        "tools_missing": sorted(expected - used),
        "tools_extra": sorted(used - expected),
        "tools_match": expected == used,
        "correct": correct,
        "checks": check_lines,
        "answer": answer,
        "error": error,
        "trace": trace,
    }


# ===================================================================== aggregation

NUMERIC = ["wall_ms", "llm_calls", "llm_ms", "tool_calls", "tool_ms", "overhead_ms", "input_tokens",
           "output_tokens", "total_tokens", "cost_usd"]


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0, "min": 0, "max": 0}
    return {"mean": round(statistics.fmean(values), 6), "min": min(values), "max": max(values)}


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0
    ordered = sorted(values)
    rank = math.ceil(round(p / 100 * len(ordered), 9))  # nearest rank: at least p% of the values are this or lower
    return ordered[max(0, rank - 1)]


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    overall: dict[str, Any] = {}
    for agent in AGENTS:
        rs = [r for r in runs if r["agent"] == agent]
        ok = [r for r in rs if not r["error"]]  # timing and cost averages ignore failed runs
        walls = [r["wall_ms"] for r in ok]
        overall[agent] = {
            "runs": len(rs),
            "accuracy": round(100 * sum(r["correct"] for r in rs) / len(rs), 1) if rs else 0,
            "tools_match_pct": round(100 * sum(r["tools_match"] for r in rs) / len(rs), 1) if rs else 0,
            "p50_ms": round(statistics.median(walls), 1) if walls else 0,
            "p95_ms": round(_pct(walls, 95), 1),
            "errors": sum(1 for r in rs if r["error"]),
            "tool_errors": sum(r["tool_errors"] for r in rs),
            "turn_limit_hits": sum(r["hit_turn_limit"] for r in rs),
            "fallbacks": sum(r["fallback"] for r in rs),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rs), 5),
            "total_tokens": sum(r["total_tokens"] for r in rs),
            "total_tool_calls": sum(r["tool_calls"] for r in rs),
            **{f"avg_{k}": round(statistics.fmean([r[k] for r in ok]), 6) if ok else 0 for k in NUMERIC},
        }

    per_query = []
    wins = {"faster": {"plain": 0, "langgraph": 0, "tie": 0}, "cheaper": {"plain": 0, "langgraph": 0, "tie": 0},
            "more_accurate": {"plain": 0, "langgraph": 0, "tie": 0}, "fewer_tool_calls": {"plain": 0, "langgraph": 0, "tie": 0}}
    for q in QUERIES:
        row: dict[str, Any] = {"query_id": q["id"], "text": q["text"], "expected": q["expected"],
                               "expected_tools": q["expected_tools"]}
        for agent in AGENTS:
            rs = [r for r in runs if r["agent"] == agent and r["query_id"] == q["id"]]
            row[agent] = {
                "runs": len(rs),
                "correct": sum(r["correct"] for r in rs),
                "tools_used": sorted({t for r in rs for t in r["tools_used"]}),
                "answers": [r["answer"] for r in rs],
                "errors": sum(1 for r in rs if r["error"]),
                "ok_runs": sum(1 for r in rs if not r["error"]),
                **{k: _stats([r[k] for r in rs if not r["error"]]) for k in NUMERIC},
            }
        p, g = row["plain"], row["langgraph"]
        if p["ok_runs"] and g["ok_runs"]:
            for key, metric, higher_better in (("faster", "wall_ms", False), ("cheaper", "cost_usd", False),
                                               ("fewer_tool_calls", "tool_calls", False)):
                a, b = p[metric]["mean"], g[metric]["mean"]
                wins[key]["tie" if a == b else ("plain" if (a < b) != higher_better else "langgraph")] += 1
            a, b = p["correct"] / p["runs"], g["correct"] / g["runs"]
            wins["more_accurate"]["tie" if a == b else ("plain" if a > b else "langgraph")] += 1
        per_query.append(row)
    return {"overall": overall, "per_query": per_query, "head_to_head": wins}


# ===================================================================== safety: who may start runs, and when to stop

LOCAL_NAMES = {"127.0.0.1", "localhost", "::1", "::ffff:127.0.0.1"}


def local_only(request: Request) -> None:
    """Runs cost money and use this computer's API key, so only a page opened on this computer may control them."""
    origin = request.headers.get("origin")
    names = [request.url.hostname, request.client.host if request.client else None, urlsplit(origin).hostname if origin else "localhost"]
    if any(name not in LOCAL_NAMES for name in names):
        raise HTTPException(403, "for safety, this only works in a browser on the computer that runs the server, at http://127.0.0.1")


def stop_reason(stop_asked: bool, spent: float, limit: float | None) -> str | None:
    """Why an experiment should end now, or None to carry on. Checked between runs, so a limit can be passed by one run."""
    if stop_asked:
        return "you stopped it"
    if limit is not None and spent >= limit:
        return f"the spending limit of ${limit:.2f} was reached"
    return None


def write_safely(path: Path, text: str) -> None:
    """Replaces the file only once the new one is complete, so being killed while saving can't lose earlier results."""
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


# ===================================================================== experiments


class Experiment:
    def __init__(self, model: str, repeats: int, fake: bool, max_usd: float | None = None) -> None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.id = f"{stamp}_{model}{'_fake' if fake else ''}"
        self.model, self.repeats, self.fake = model, repeats, fake
        self.status = "running"
        self.error: str | None = None
        self.max_usd, self.stop_asked = None if fake else max_usd, False
        self.stopped_because: str | None = None
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: str | None = None
        self.runs: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.cond = threading.Condition()
        self.total = len(QUERIES) * repeats * len(AGENTS)

    def emit(self, event: dict[str, Any]) -> None:
        with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id, "model": self.model, "model_label": MODELS[self.model]["label"],
            "repeats": self.repeats, "fake": self.fake, "status": self.status, "error": self.error,
            "stopped_because": self.stopped_because,
            "started_at": self.started_at, "finished_at": self.finished_at, "total": self.total,
            "done": len(self.runs), "fairness": FAIRNESS, "one_time": ONE_TIME,
            "runs": self.runs, "summary": summarize(self.runs),
        }

    def save(self) -> None:
        RESULTS_DIR.mkdir(exist_ok=True)
        write_safely(RESULTS_DIR / f"{self.id}.json", json.dumps(self.snapshot(), indent=1, default=str))
        write_safely(RESULTS_DIR / f"{self.id}.csv", runs_csv(self.runs))

    def run(self) -> None:
        try:
            client = FakeClient() if self.fake else anthropic.Anthropic()
            with ThreadPoolExecutor(max_workers=len(AGENTS)) as pool:
                for query, repeat in [(q, n) for q in QUERIES for n in range(1, self.repeats + 1)]:
                    self.stopped_because = stop_reason(self.stop_asked, sum(r["cost_usd"] for r in self.runs), self.max_usd)
                    if self.stopped_because:
                        break
                    futures = [pool.submit(run_one, a, query, repeat, self.model, client) for a in AGENTS]
                    for f in futures:
                        result = f.result()
                        self.runs.append(result)
                        self.emit({"type": "run", "run": result, "done": len(self.runs), "total": self.total})
                    self.save()
            self.status = "stopped" if self.stopped_because else "finished"
        except Exception as exc:  # noqa: BLE001 - shown on the page and saved with the results
            self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"
        self.finished_at = datetime.now().isoformat(timespec="seconds")
        self.save()
        self.emit({"type": "end", "status": self.status, "error": self.error})


def runs_csv(runs: list[dict[str, Any]]) -> str:
    cols = ["agent", "query_id", "repeat", "model", "correct", "wall_ms", "llm_calls", "llm_ms", "tool_calls",
            "tool_ms", "overhead_ms", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
            "total_tokens", "cost_usd", "tools_used", "tools_match", "tool_errors", "stop_reason",
            "hit_turn_limit", "fallback", "error", "answer"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(cols)
    for r in runs:
        writer.writerow([" ".join(r[c]) if c == "tools_used" else r[c] for c in cols])
    return buf.getvalue()


EXPERIMENTS: dict[str, Experiment] = {}
DEFAULT_FAKE = False


def _load(exp_id: str) -> dict[str, Any]:
    if exp_id in EXPERIMENTS:
        return EXPERIMENTS[exp_id].snapshot()
    path = RESULTS_DIR / f"{Path(exp_id).name}.json"
    if not path.is_file():
        raise HTTPException(404, "experiment not found")
    return mark_interrupted(json.loads(path.read_text(encoding="utf-8")))


def mark_interrupted(saved: dict[str, Any]) -> dict[str, Any]:
    """A file that still says "running" belongs to a server that was closed or killed during the run."""
    return {**saved, "status": "interrupted"} if saved.get("status") == "running" else saved


# ===================================================================== HTTP API

app = FastAPI(title="Agent benchmark")


class StartRequest(BaseModel):
    model: str
    repeats: int = Field(3, ge=1, le=10)
    fake: bool = False
    max_usd: float | None = Field(1.0, gt=0, le=1000)  # null: no limit


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    agents = {
        key: {"label": a["label"], "framework": a["framework"], "file": a["file"],
              "system_prompt": a["module"].SYSTEM_PROMPT, "max_turns": a["module"].MAX_TURNS,
              "tools": [{"name": t["name"], "description": t["description"],
                         "params": list(t["input_schema"].get("properties", {}))} for t in a["module"].TOOLS]}
        for key, a in AGENTS.items()
    }
    # Rough estimate per run: ~4 model calls of ~2,500 input and ~500 output tokens.
    estimate = {m: round(4 * cost_usd(m, 2500, 500, 0, 0), 4) for m in MODELS}
    return {"agents": agents, "models": MODELS, "queries": QUERIES, "fairness": FAIRNESS,
            "one_time": ONE_TIME, "estimate_per_run_usd": estimate, "default_fake": DEFAULT_FAKE,
            "running": next((e.id for e in EXPERIMENTS.values() if e.status == "running"), None)}


@app.post("/api/experiments/{exp_id}/stop", dependencies=[Depends(local_only)])
def stop(exp_id: str) -> dict[str, bool]:
    exp = EXPERIMENTS.get(exp_id)
    if exp is None:
        raise HTTPException(404, "experiment not running in this server")
    if exp.status != "running":
        raise HTTPException(409, "it has already ended")
    exp.stop_asked = True
    return {"stopping": True}


@app.post("/api/experiments", dependencies=[Depends(local_only)])
def start(req: StartRequest) -> dict[str, str]:
    if req.model not in MODELS:
        raise HTTPException(400, "unknown model")
    if any(e.status == "running" for e in EXPERIMENTS.values()):
        raise HTTPException(409, "an experiment is already running")
    exp = Experiment(req.model, req.repeats, req.fake, req.max_usd)
    EXPERIMENTS[exp.id] = exp
    threading.Thread(target=exp.run, daemon=True).start()
    return {"id": exp.id}


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str) -> dict[str, Any]:
    return _load(exp_id)


@app.get("/api/experiments/{exp_id}/stream")
def stream(exp_id: str) -> StreamingResponse:
    exp = EXPERIMENTS.get(exp_id)
    if exp is None:
        raise HTTPException(404, "experiment not running in this server")

    def events():
        sent = 0
        while True:
            with exp.cond:
                if sent >= len(exp.events):
                    exp.cond.wait(timeout=15)
                batch = exp.events[sent:]
            if not batch:
                yield ": keep-alive\n\n"
                continue
            for event in batch:
                sent += 1
                payload = dict(event)
                if event["type"] == "run":
                    payload["summary"] = summarize(exp.runs[: event["done"]])
                yield f"data: {json.dumps(payload, default=str)}\n\n"
                if event["type"] == "end":
                    return

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/experiments/{exp_id}/csv")
def export_csv(exp_id: str) -> Response:
    data = _load(exp_id)
    return Response(runs_csv(data["runs"]), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{exp_id}.csv"'})


@app.get("/api/results")
def list_results() -> list[dict[str, Any]]:
    out = []
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True) if RESULTS_DIR.is_dir() else []:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("id") not in EXPERIMENTS:
                d = mark_interrupted(d)
            out.append({k: d.get(k) for k in ("id", "model_label", "repeats", "fake", "status", "started_at", "done", "total")})
        except (OSError, ValueError, AttributeError):  # not a readable result file
            continue
    return out


def main() -> None:
    global DEFAULT_FAKE
    parser = argparse.ArgumentParser(description="Plain loop vs LangGraph benchmark")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--fake", action="store_true", help="tick 'dry run' by default (no API calls)")
    args = parser.parse_args()
    DEFAULT_FAKE = args.fake
    print("Measuring import times...")
    measure_one_time()
    print(f"Fairness checks: {FAIRNESS}")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
