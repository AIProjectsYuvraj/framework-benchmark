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

import anthropic
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import langgraph_agent
import simple_agent

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
FIXTURES = HERE / "fixtures" / "notes"
QUERIES: list[dict[str, Any]] = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))

AGENTS = {
    "plain": {"label": "Plain loop", "framework": "Hand-written while loop (Anthropic SDK only)",
              "module": simple_agent, "file": "simple_agent.py"},
    "langgraph": {"label": "LangGraph", "framework": "LangGraph StateGraph (agent ⇄ tools)",
                  "module": langgraph_agent, "file": "langgraph_agent.py"},
}

# $ per million tokens. Cache prices: reads as published; writes estimated at 1.25x input.
MODELS = {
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
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=120)
        return round(float(out.stdout.strip().splitlines()[-1]), 1)
    except Exception:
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

FAKE_SCRIPTS: dict[int, tuple[list[list[tuple[str, dict]]], str]] = {
    1: ([[("calculator", {"expression": "2340 * 0.175"})]], "17.5% of 2,340 is 409.5."),
    2: ([[("calculator", {"expression": "1200 * 30 * 3000 / 1000000 * 4"})]],
        "The monthly cost is $432."),
    3: ([[("unit_convert", {"value": 72, "from_unit": "km", "to_unit": "miles"})]],
        "72 km is about 44.74 miles."),
    4: ([[("get_time", {})]], "Today's date is {today}."),
    5: ([], "The capital of France is Paris."),
    6: ([[("calculator", {"expression": "2 ** 10"})], [("save_note", {"name": "power", "text": "1024"})]],
        "2^10 = 1024, and I saved it in the note 'power'."),
    7: ([[("read_note", {"name": "budget"})], [("calculator", {"expression": "2000 * 1.15"})]],
        "Your budget is 2000; with 15% tax the total is 2300."),
    8: ([[("list_notes", {})]], "You have 2 notes: budget and shopping."),
    9: ([[("unit_convert", {"value": 5, "from_unit": "miles", "to_unit": "km"})],
         [("calculator", {"expression": "8.04672 * 3"})],
         [("save_note", {"name": "run", "text": "24.14 km"})]],
        "5 miles is 8.047 km; times 3 that is 24.14 km, saved in the note 'run'."),
    10: ([[("read_note", {"name": "does-not-exist"})]], "The note 'does-not-exist' was not found."),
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
            blocks = [NS(type="tool_use", id=f"fake_{uuid.uuid4().hex[:8]}", name=n, input=a) for n, a in steps[step]]
            return NS(content=blocks, stop_reason="tool_use", model=f"{model} (fake)", usage=usage)
        text = final.format(today=datetime.now().strftime("%Y-%m-%d"))
        return NS(content=[NS(type="text", text=text)], stop_reason="end_turn", model=f"{model} (fake)", usage=usage)


# ===================================================================== checking answers


def _numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def evaluate(query: dict[str, Any], answer: str, tools_used: list[str], notes_dir: Path) -> tuple[bool, list[str]]:
    """Apply every check in the query. Returns (all passed, one line per check)."""
    results = []
    lower = answer.lower()
    for check in query["checks"]:
        kind = check["type"]
        if kind == "contains_number":
            ok = any(abs(n - check["value"]) <= check["tolerance"] for n in _numbers(answer))
            ok = ok or any(t in lower for t in check.get("or_text", []))
            desc = f"answer contains {check['value']:g} (±{check['tolerance']:g})"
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
            ok = path.is_file() and check["contains"] in path.read_text(encoding="utf-8")
            desc = f"note '{check['name']}' saved with '{check['contains']}'"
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
    except Exception as exc:  # an API error must not stop the experiment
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
    return ordered[min(len(ordered) - 1, max(0, round(p / 100 * len(ordered) + 0.5) - 1))]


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


# ===================================================================== experiments


class Experiment:
    def __init__(self, model: str, repeats: int, fake: bool) -> None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.id = f"{stamp}_{model}{'_fake' if fake else ''}"
        self.model, self.repeats, self.fake = model, repeats, fake
        self.status = "running"
        self.error: str | None = None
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
            "started_at": self.started_at, "finished_at": self.finished_at, "total": self.total,
            "done": len(self.runs), "fairness": FAIRNESS, "one_time": ONE_TIME,
            "runs": self.runs, "summary": summarize(self.runs),
        }

    def save(self) -> None:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"{self.id}.json").write_text(json.dumps(self.snapshot(), indent=1, default=str), encoding="utf-8")
        (RESULTS_DIR / f"{self.id}.csv").write_text(runs_csv(self.runs), encoding="utf-8")

    def run(self) -> None:
        try:
            client = FakeClient() if self.fake else anthropic.Anthropic()
            with ThreadPoolExecutor(max_workers=len(AGENTS)) as pool:
                for query in QUERIES:
                    for repeat in range(1, self.repeats + 1):
                        futures = [pool.submit(run_one, a, query, repeat, self.model, client) for a in AGENTS]
                        for f in futures:
                            result = f.result()
                            self.runs.append(result)
                            self.emit({"type": "run", "run": result, "done": len(self.runs), "total": self.total})
                        self.save()
            self.status = "finished"
        except Exception as exc:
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
    return json.loads(path.read_text(encoding="utf-8"))


# ===================================================================== HTTP API

app = FastAPI(title="Agent benchmark")


class StartRequest(BaseModel):
    model: str
    repeats: int = Field(3, ge=1, le=10)
    fake: bool = False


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
    # Rough estimate per run: ~3 model calls of ~2,500 input and ~500 output tokens.
    estimate = {m: round(3 * cost_usd(m, 2500, 500, 0, 0), 4) for m in MODELS}
    return {"agents": agents, "models": MODELS, "queries": QUERIES, "fairness": FAIRNESS,
            "one_time": ONE_TIME, "estimate_per_run_usd": estimate, "default_fake": DEFAULT_FAKE,
            "running": next((e.id for e in EXPERIMENTS.values() if e.status == "running"), None)}


@app.post("/api/experiments")
def start(req: StartRequest) -> dict[str, str]:
    if req.model not in MODELS:
        raise HTTPException(400, "unknown model")
    if any(e.status == "running" for e in EXPERIMENTS.values()):
        raise HTTPException(409, "an experiment is already running")
    exp = Experiment(req.model, req.repeats, req.fake)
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
            out.append({k: d.get(k) for k in ("id", "model_label", "repeats", "fake", "status", "started_at", "done", "total")})
        except Exception:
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
