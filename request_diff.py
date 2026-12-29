"""Request diff: what does each agent framework actually send to Claude?

Every agent talks to Claude through a small recording proxy inside this server. The proxy forwards
each call to the Anthropic API unchanged and keeps a copy of the exact request: system prompt,
messages, tool definitions, settings and headers. The page then shows what each framework added
compared with the plain loop.

Frameworks: plain loop, LangGraph, LangGraph with LangChain, CrewAI, Google ADK, Microsoft Agent Framework.
All get the same model, the same system prompt and the same 6 tools, written the way each
framework's own docs show. Nothing else is configured, so the defaults are what gets measured.

    pip install -r requirements-diff.txt     (Python 3.12 or 3.13; CrewAI does not support 3.14 yet)
    set ANTHROPIC_API_KEY=sk-ant-...         (or enter the key on the page, or: ant auth login)
    python request_diff.py                   then open http://127.0.0.1:8002

    python request_diff.py --fake            dry runs by default: the proxy answers itself, no API calls
    python request_diff.py --pack packs/shop your own tools and questions (see tool_pack.py)

API keys are forwarded to Anthropic but never saved or shown. A key entered on the page stays in memory until the
server stops.
"""

import os

# Turn off framework telemetry before any framework is imported: requests should go to Anthropic only.
for _key, _value in {"CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
                     "OTEL_SDK_DISABLED": "true", "ANONYMIZED_TELEMETRY": "false",
                     "LANGSMITH_TRACING": "false"}.items():
    os.environ.setdefault(_key, _value)

import argparse
import asyncio
import contextlib
import difflib
import importlib.metadata
import importlib.util
import io
import json
import platform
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
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import langgraph_agent
import simple_agent
import tool_pack
from benchmark import (
    FAKE_SCRIPTS,
    FIXTURES,
    MODELS,
    QUERIES,
    RESULTS_DIR,
    _pct,
    cost_usd,
    evaluate,
    fill,
    local_only,
    mark_interrupted,
    stop_reason,
    write_safely,
)
from tool_pack import Toolkit

HERE = Path(__file__).parent
UPSTREAM = "https://api.anthropic.com"
PORT = 8002
MAX_TURNS = simple_agent.MAX_TURNS
SYSTEM_PROMPT = simple_agent.SYSTEM_PROMPT
STRESS_QUERIES: list[dict[str, Any]] = json.loads((HERE / "stress_queries.json").read_text(encoding="utf-8"))
SUITES = {"standard": QUERIES, "stress": STRESS_QUERIES}  # plus "custom" when a pack is loaded
ALL_QUERIES = QUERIES + STRESS_QUERIES
PACK: tool_pack.Pack | None = None


def set_pack(pack: tool_pack.Pack) -> None:
    """Add a pack's questions as the "custom" suite."""
    global PACK
    PACK = pack
    SUITES["custom"] = pack.questions
    ALL_QUERIES[:] = QUERIES + STRESS_QUERIES + pack.questions

# Dry-run scripts for the stress queries. Long answers are about 1,200 tokens, so a request with a lower
# max_tokens gets cut off by the fake model exactly as the real API would cut it off.
LONG_ANSWER_TOKENS = 1200
_LONG = "Compound interest explained. " + "Interest is added to the balance and then earns interest itself. " * 90
_MEAL = "Weekly meal plan using milk, eggs and bread. " + "Monday breakfast uses eggs on bread with a glass of milk. " * 80
STRESS_FAKE: dict[int, tuple[list[list[tuple[str, dict]]], str]] = {
    101: ([], _LONG),
    102: ([[("read_note", {"name": "shopping"})]], _MEAL),
    103: ([[("read_note", {"name": "holiday-plans"})]], "The note 'holiday-plans' was not found."),
    104: ([[("unit_convert", {"value": 5, "from_unit": "parsecs", "to_unit": "km"})]],
          "Sorry, the converter cannot convert parsecs: that unit is not supported."),
    105: ([[("read_note", {"name": "budget-2027"})], [("read_note", {"name": "budget"})]],
          "There is no note called budget-2027, so I read 'budget' instead: the amount is 2000."),
}
LONG_IDS = {101, 102}

FRAMEWORKS: dict[str, dict[str, Any]] = {
    "plain": {"label": "Plain loop", "package": "anthropic", "module": "anthropic",
              "how": "Hand-written loop on the Anthropic SDK (the baseline)"},
    "langgraph": {"label": "LangGraph", "package": "langgraph", "module": "langgraph",
                  "how": "StateGraph with agent and tools nodes, Anthropic SDK inside"},
    "langchain": {"label": "LangGraph + LangChain", "package": "langchain", "module": "langchain_anthropic",
                  "how": "LangChain's create_agent (which runs on LangGraph) with its ChatAnthropic model wrapper"},
    "crewai": {"label": "CrewAI", "package": "crewai", "module": "crewai",
               "how": "One Agent (role, goal, backstory = our prompt) and one Task, run by a Crew"},
    "adk": {"label": "Google ADK", "package": "google-adk", "module": "google.adk",
            "how": "LlmAgent with AnthropicLlm, run by InMemoryRunner"},
    "agent_framework": {"label": "Microsoft Agent Framework", "package": "agent-framework-core",
                        "module": "agent_framework", "how": "Agent with AnthropicClient"},
}


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


# What a program has to load before it can use each framework, exactly as the runners below do.
STARTUP = {
    "plain": "import anthropic",
    "langgraph": "import anthropic; from langgraph.graph import StateGraph",
    "langchain": "from langchain.agents import create_agent; from langchain_anthropic import ChatAnthropic",
    "crewai": "import anthropic; from crewai import LLM, Agent, Crew, Task; from crewai.tools import tool",
    "adk": "import anthropic; from google.adk.agents import LlmAgent; from google.adk.models.anthropic_llm import AnthropicLlm; "
           "from google.adk.runners import InMemoryRunner",
    "agent_framework": "import anthropic; from agent_framework import Agent; from agent_framework.anthropic import AnthropicClient",
}
_startup: dict[str, float | None] = {}


def _startup_ms(fw: str) -> float | None:
    """Loading time in a new Python process, so that nothing is loaded already."""
    code = f"import time; t = time.perf_counter(); {STARTUP[fw]}; print((time.perf_counter() - t) * 1000)"
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True)
        return round(float(done.stdout.strip().splitlines()[-1]), 1)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def startup_times() -> dict[str, float | None]:
    """Measured once per server, one framework at a time. The faster of two rounds, as other programs can only slow it down."""
    if not _startup:
        rounds = [{fw: _startup_ms(fw) for fw in FRAMEWORKS} for _ in range(2)]
        _startup.update({fw: min((ms for r in rounds if (ms := r[fw]) is not None), default=None) for fw in FRAMEWORKS})
    return dict(_startup)


# ===================================================================== the same 6 tools, as Python functions
# Frameworks build tool definitions from a function's name, type hints and docstring. Each function
# runs the exact same code as the plain agent (simple_agent.run_tool) and records the call.


def make_tools(notes_dir: Path, trace: list[dict[str, Any]], raise_errors: bool = False) -> list[Callable[..., str]]:
    """raise_errors=False: a failing tool returns "error: ..." text (what the standard suite uses).
    raise_errors=True: a failing tool raises its exception, as ordinary Python code does, so the framework's
    own default error handling decides what happens next (the stress suite)."""

    def call(tool: str, /, **args: Any) -> str:  # positional-only, so a tool argument called `name` can't clash
        t0, started = time.time(), time.perf_counter()

        def record(output: str, is_error: bool) -> None:
            trace.append({"type": "tool_call", "name": tool, "args": args, "is_error": is_error, "raised": raise_errors and is_error,
                          "t0": t0, "duration_ms": round((time.perf_counter() - started) * 1000, 3), "output": output[:500]})

        if not raise_errors:
            output, is_error = simple_agent.run_tool(tool, args, notes_dir)
            record(output, is_error)
            return output
        extra = {"notes_dir": notes_dir} if tool in simple_agent.NOTE_TOOLS else {}
        try:
            output = simple_agent.TOOL_FUNCTIONS[tool](**args, **extra)
        except Exception as exc:
            record(f"{type(exc).__name__}: {exc}", True)
            raise
        record(output, False)
        return output

    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression, e.g. '1200 * 30 / 4'.

        Args:
            expression: The expression
        """
        return call("calculator", expression=expression)

    def get_time() -> str:
        """Get the current local date and time."""
        return call("get_time")

    def unit_convert(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a value between units: km/miles, kg/lb, C/F (temperature), l/gal.

        Args:
            value: The value to convert
            from_unit: e.g. km, miles, kg, lb, C, F, l, gal
            to_unit: The target unit
        """
        return call("unit_convert", value=value, from_unit=from_unit, to_unit=to_unit)

    def save_note(name: str, text: str) -> str:
        """Save a short text note under a name.

        Args:
            name: Note name, letters and digits only
            text: The note's content
        """
        return call("save_note", name=name, text=text)

    def read_note(name: str) -> str:
        """Read a saved note by name.

        Args:
            name: Note name
        """
        return call("read_note", name=name)

    def list_notes() -> str:
        """List the names of all saved notes."""
        return call("list_notes")

    return [calculator, get_time, unit_convert, save_note, read_note, list_notes]


BUILT_IN = Toolkit(SYSTEM_PROMPT, simple_agent.TOOLS, make_tools, simple_agent.run_tool)


# ===================================================================== one runner per framework
# Each takes the same inputs and returns the final answer text. base_url points at the proxy.


def run_plain(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    client = anthropic.Anthropic(base_url=base_url, api_key=api_key)
    return simple_agent.run_agent(task, model=model, client=client, trace=trace, notes_dir=notes_dir,
                                  tools=kit.definitions, run=kit.run, system=kit.system_prompt, fallback=False)


def run_langgraph(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    client = anthropic.Anthropic(base_url=base_url, api_key=api_key)
    return langgraph_agent.run_agent(task, model=model, client=client, trace=trace, notes_dir=notes_dir,
                                     tools=kit.definitions, run=kit.run, system=kit.system_prompt, fallback=False)


def run_langchain(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    from langchain.agents import create_agent
    from langchain_anthropic import ChatAnthropic

    settings: dict[str, Any] = {"model": model, "base_url": base_url, **({"api_key": api_key} if api_key else {})}
    agent = create_agent(ChatAnthropic(**settings), tools=kit.functions(notes_dir, trace, raise_errors), system_prompt=kit.system_prompt)
    final = agent.invoke({"messages": [{"role": "user", "content": task}]}, {"recursion_limit": 2 * MAX_TURNS + 5})
    return str(final["messages"][-1].text)


def run_crewai(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    from crewai import LLM, Agent, Crew, Task
    from crewai.tools import tool as crew_tool

    llm = LLM(model=f"anthropic/{model}", base_url=base_url, api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
    agent = Agent(role="Assistant", goal="Answer the user's request", backstory=kit.system_prompt, llm=llm,
                  tools=[crew_tool(f) for f in kit.functions(notes_dir, trace, raise_errors)], max_iter=MAX_TURNS, verbose=False)
    job = Task(description=task, expected_output="The answer to the user's request", agent=agent)
    return str(Crew(agents=[agent], tasks=[job], verbose=False).kickoff())


def run_adk(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    from google.adk.agents import LlmAgent
    from google.adk.agents.run_config import RunConfig
    from google.adk.models.anthropic_llm import AnthropicLlm
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    tools: list[Any] = [*kit.functions(notes_dir, trace, raise_errors)]

    async def go() -> str:
        llm = AnthropicLlm(model=model, client=anthropic.AsyncAnthropic(base_url=base_url, api_key=api_key))
        agent = LlmAgent(name="assistant", model=llm, instruction=kit.system_prompt, tools=tools)
        runner = InMemoryRunner(agent=agent, app_name="request_diff")
        session = await runner.session_service.create_session(app_name="request_diff", user_id="user")
        message = types.Content(role="user", parts=[types.Part(text=task)])
        answer = ""
        async for event in runner.run_async(user_id="user", session_id=session.id, new_message=message,
                                            run_config=RunConfig(max_llm_calls=MAX_TURNS)):
            if event.is_final_response() and event.content and event.content.parts:
                answer = "".join(p.text or "" for p in event.content.parts)
        return answer

    return asyncio.run(go())


def run_agent_framework(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    from agent_framework import Agent
    from agent_framework.anthropic import AnthropicClient

    async def go() -> str:
        client = AnthropicClient(model=model, anthropic_client=anthropic.AsyncAnthropic(base_url=base_url, api_key=api_key))
        client.function_invocation_configuration["max_iterations"] = MAX_TURNS
        agent = Agent(client=client, name="assistant", instructions=kit.system_prompt,
                      tools=kit.functions(notes_dir, trace, raise_errors))
        response = await agent.run(task)
        return response.text

    return asyncio.run(go())


RUNNERS: dict[str, Callable[..., str]] = {
    "plain": run_plain, "langgraph": run_langgraph, "langchain": run_langchain, "crewai": run_crewai,
    "adk": run_adk, "agent_framework": run_agent_framework,
}


# ===================================================================== the recording proxy

CAPTURES: dict[str, list[dict[str, Any]]] = {}  # run id -> every request that run made
FAKE_RUNS: set[str] = set()                     # run ids the proxy answers itself (dry run)
HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding", "keep-alive"}
SECRET_HEADERS = {"x-api-key", "authorization", "cookie"}
_http: httpx.AsyncClient | None = None


def _tls_verify() -> Any:
    """Trust the operating system's certificates (company networks that inspect HTTPS add their own root
    certificate there). Falls back to Python's built-in list if truststore is missing."""
    if os.environ.get("SSL_CERT_FILE"):
        return True  # httpx reads SSL_CERT_FILE itself
    try:
        import ssl

        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


THINKING = ("thinking", "redacted_thinking")


def _parse_response(data: bytes, content_type: str, status: int) -> dict[str, Any]:
    """Usage, stop reason and requested tools from a JSON or streamed (SSE) Messages response."""
    out: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                           "stop_reason": None, "served_by": None, "tool_requests": [], "thinking_blocks": 0,
                           "streamed": False, "error": None}
    text = data.decode("utf-8", errors="replace")
    if status >= 400:
        out["error"] = text[:800]
        return out

    def take_usage(u: dict[str, Any]) -> None:
        for src, dst in (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                         ("cache_read_input_tokens", "cache_read_tokens"),
                         ("cache_creation_input_tokens", "cache_write_tokens")):
            if u.get(src) is not None:
                out[dst] = u[src]

    if "event-stream" in content_type:
        out["streamed"] = True
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "message_start":
                msg = ev.get("message", {})
                out["served_by"] = msg.get("model")
                take_usage(msg.get("usage", {}))
            elif ev.get("type") == "content_block_start" and ev.get("content_block", {}).get("type") == "tool_use":
                out["tool_requests"].append(ev["content_block"].get("name"))
            elif ev.get("type") == "content_block_start" and ev.get("content_block", {}).get("type") in THINKING:
                out["thinking_blocks"] += 1
            elif ev.get("type") == "message_delta":
                out["stop_reason"] = ev.get("delta", {}).get("stop_reason") or out["stop_reason"]
                take_usage(ev.get("usage", {}))
        return out
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        return out
    if isinstance(msg, dict):
        out["served_by"] = msg.get("model")
        out["stop_reason"] = msg.get("stop_reason")
        take_usage(msg.get("usage") or {})
        out["thinking_blocks"] = sum(isinstance(b, dict) and b.get("type") in THINKING for b in msg.get("content") or [])
        out["tool_requests"] = [b.get("name") for b in msg.get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use"]
    return out


def _fake_message(body: dict[str, Any]) -> dict[str, Any]:
    """Dry run: replay the scripted tool calls for the query (the same script as benchmark.py's dry run), so
    every real tool is exercised with real arguments. Tokens are estimated from request size."""
    messages = body.get("messages") or []
    first = _content_text(messages[0].get("content")) if messages else ""
    query = max((q for q in ALL_QUERIES if q["text"] in first), key=lambda q: len(q["text"]), default=None)
    names = {t.get("name") for t in body.get("tools") or [] if isinstance(t, dict)}
    step = sum(1 for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)
               and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"]))
    steps, final = [], "Dry run: this is a fake answer from the proxy."
    if query and "example" in query:  # a question from a pack: replay its worked example
        steps, final = [[(c["tool"], c["args"])] for c in query["example"]["calls"]], query["example"]["answer"]
    elif query:
        steps, final = {**FAKE_SCRIPTS, **STRESS_FAKE}[query["id"]]
    calls = [(n, {k: fill(v) for k, v in a.items()}) for n, a in steps[step]] if step < len(steps) else []
    calls = [(n, a) for n, a in calls if n in names]
    if calls:
        # Claude often thinks before it calls a tool. This shows which frameworks send that thinking back, as the API asks.
        content = [{"type": "thinking", "thinking": "", "signature": "fake"},
                   *({"type": "tool_use", "id": f"toolu_fake{uuid.uuid4().hex[:12]}", "name": n, "input": a} for n, a in calls)]
        stop = "tool_use"
    else:
        text, stop, out_tokens = fill(final), "end_turn", 20
        if query and query["id"] in LONG_IDS:
            limit = int(body.get("max_tokens") or LONG_ANSWER_TOKENS)
            out_tokens = min(LONG_ANSWER_TOKENS, limit)
            if limit < LONG_ANSWER_TOKENS:  # cut off, as the real API does at max_tokens
                words = text.split()
                text, stop = " ".join(words[: int(len(words) * limit / LONG_ANSWER_TOKENS)]), "max_tokens"
        content = [{"type": "text", "text": text}]
    return {"id": f"msg_fake{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant",
            "model": f"{body.get('model')} (fake)", "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": max(1, len(json.dumps(body)) // 4),
                      "output_tokens": out_tokens if not calls else 20,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}


def _fake_sse(msg: dict[str, Any]) -> bytes:
    def ev(kind: str, data: dict[str, Any]) -> str:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"

    start: dict[str, Any] = {**msg, "content": [], "stop_reason": None, "usage": {**msg["usage"], "output_tokens": 1}}
    parts = [ev("message_start", {"message": start})]
    for i, block in enumerate(msg["content"]):
        if block["type"] == "text":
            parts.append(ev("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}}))
            parts.append(ev("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": block["text"]}}))
        elif block["type"] == "thinking":
            parts.append(ev("content_block_start", {"index": i, "content_block": {**block, "signature": ""}}))
            parts.append(ev("content_block_delta", {"index": i, "delta": {"type": "signature_delta", "signature": block["signature"]}}))
        else:
            parts.append(ev("content_block_start", {"index": i, "content_block": {**block, "input": {}}}))
            parts.append(ev("content_block_delta", {"index": i, "delta": {"type": "input_json_delta",
                                                                          "partial_json": json.dumps(block["input"])}}))
        parts.append(ev("content_block_stop", {"index": i}))
    parts.append(ev("message_delta", {"delta": {"stop_reason": msg["stop_reason"], "stop_sequence": None},
                                      "usage": {"output_tokens": msg["usage"]["output_tokens"]}}))
    parts.append(ev("message_stop", {}))
    return "".join(parts).encode()


app = FastAPI(title="Request diff")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.api_route("/proxy/{run_id}/{path:path}", methods=["GET", "POST"])
async def proxy(run_id: str, path: str, request: Request) -> Response:
    if run_id not in CAPTURES:  # only for runs this program started
        raise HTTPException(404, "unknown run")
    raw = await request.body()
    try:
        body: Any = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        body = raw.decode("utf-8", errors="replace")[:2000]
    entry: dict[str, Any] = {
        "method": request.method, "path": "/" + path + (f"?{request.url.query}" if request.url.query else ""),
        "headers": {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS | SECRET_HEADERS},
        "body": body, "status": None, "latency_ms": None, "t0": time.time(), "t1": None,
    }
    CAPTURES[run_id].append(entry)
    started = time.perf_counter()

    if run_id in FAKE_RUNS:
        await asyncio.sleep(0.05)
        if path.rstrip("/").endswith("messages") and isinstance(body, dict):
            msg = _fake_message(body)
            if body.get("stream"):
                data, ctype = _fake_sse(msg), "text/event-stream"
            else:
                data, ctype = json.dumps(msg).encode(), "application/json"
        elif path.rstrip("/").endswith("count_tokens") and isinstance(body, dict):
            data, ctype = json.dumps({"input_tokens": len(json.dumps(body)) // 4}).encode(), "application/json"
        else:
            data, ctype = b"{}", "application/json"
        entry.update(t1=time.time(), status=200, latency_ms=round((time.perf_counter() - started) * 1000, 1),
                     **_parse_response(data, ctype, 200))
        return Response(data, media_type=ctype)

    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), verify=_tls_verify())
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    headers["accept-encoding"] = "identity"  # so the copy we keep is readable
    upstream = _http.build_request(request.method, f"{UPSTREAM}/{path}", params=request.url.query or None,
                                   headers=headers, content=raw)
    try:
        resp = await _http.send(upstream, stream=True)
    except httpx.HTTPError as exc:  # network or certificate problem: report it as an API error, don't crash
        message = f"proxy could not reach {UPSTREAM}: {type(exc).__name__}: {exc}"
        entry.update(t1=time.time(), status=502, latency_ms=round((time.perf_counter() - started) * 1000, 1),
                     **_parse_response(message.encode(), "text/plain", 502))
        return JSONResponse({"type": "error", "error": {"type": "api_error", "message": message}}, status_code=502)
    ctype = resp.headers.get("content-type", "")

    async def relay():
        chunks: list[bytes] = []
        try:
            async for chunk in resp.aiter_raw():
                chunks.append(chunk)
                yield chunk
        finally:
            await resp.aclose()
            entry.update(t1=time.time(), status=resp.status_code, latency_ms=round((time.perf_counter() - started) * 1000, 1),
                         **_parse_response(b"".join(chunks), ctype, resp.status_code))

    keep = {k: v for k, v in resp.headers.items()
            if k.lower() not in {"content-length", "content-encoding", "transfer-encoding", "connection"}}
    return StreamingResponse(relay(), status_code=resp.status_code, headers=keep)


# ===================================================================== the API key

PAGE_KEY: str | None = None  # entered on the page. Only ever in memory: never saved, logged or sent back


def _signed_in() -> bool:
    """Has the Anthropic SDK found another way to sign in, such as `ant auth login`?"""
    try:
        client = anthropic.Anthropic()
        return bool(client.auth_token or client.credentials)
    except Exception:  # noqa: BLE001 - a broken profile is the same as none
        return False


def key_status() -> str:
    """Where the key for real runs comes from: page, environment, login or missing."""
    if PAGE_KEY:
        return "page"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "environment"
    return "login" if _signed_in() else "missing"


async def _key_works(key: str) -> bool | None:
    """Ask Anthropic for its model list, which is free. None if there was no clear answer."""
    try:
        async with httpx.AsyncClient(timeout=15, verify=_tls_verify()) as web:
            reply = await web.get(f"{UPSTREAM}/v1/models?limit=1", headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    except httpx.HTTPError:
        return None
    return False if reply.status_code in (401, 403) else True if reply.status_code == 200 else None


def _hide_key(text: str, api_key: str | None) -> str:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    return text.replace(key, "[API key]") if key else text


# ===================================================================== one run


def _is_llm_call(c: dict[str, Any]) -> bool:
    return c["method"] == "POST" and c["path"].split("?")[0].rstrip("/").endswith("/v1/messages")


def _is_call(event: dict[str, Any], tool: str, args: dict[str, Any]) -> bool:
    """Was this a successful call of `tool` with these arguments? Ignores letter case, and 45.25 equals "45.250"."""
    if event.get("type") != "tool_call" or event["name"] != tool or event["is_error"]:
        return False

    def same(a: Any, b: Any) -> bool:
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return str(a).strip().lower() == str(b).strip().lower()

    return all(k in event["args"] and same(event["args"][k], v) for k, v in args.items())


def failure(run: dict[str, Any]) -> dict[str, str] | None:
    """Why a run failed, so a broken tool is not mistaken for a broken framework or a wrong answer."""
    if run.get("correct"):
        return None
    error = run.get("error")
    requests = run.get("requests") or []
    tools = [t for t in run.get("trace") or [] if t.get("type") == "tool_call"]
    label = FRAMEWORKS.get(run["framework"], {}).get("label", run["framework"])
    api_error = next((c["error"] for c in requests if c.get("error")), None)
    if error and api_error:
        return {"kind": "api", "detail": f"API error: {api_error[:300]}"}
    raised = next((t for t in reversed(tools) if t.get("raised")), None)
    if error and raised and raised["output"].split(": ", 1)[-1][:60] in error:
        return {"kind": "tool", "detail": f"the tool {raised['name']} raised {raised['output'][:200]}, and {label} stopped the run"}
    if error:
        return {"kind": "framework", "detail": f"{label} stopped with an error: {error[:300]}"}
    if any(c.get("stop_reason") == "max_tokens" for c in requests if _is_llm_call(c)):
        return {"kind": "cut off", "detail": "the answer was cut off by max_tokens"}
    failed = [c.removeprefix("FAIL: ") for c in run.get("checks") or [] if c.startswith("FAIL")]
    broken = sorted({t["name"] for t in tools if t["is_error"]})
    return {"kind": "answer", "detail": "the answer failed these checks: " + "; ".join(failed)
            + (f" (tool errors in this run: {', '.join(broken)})" if broken else "")}


def evaluate_run(query: dict[str, Any], answer: str, tools_used: list[str], notes_dir: Path,
                 error: str | None, truncated: bool, trace: list[dict[str, Any]] | None = None) -> tuple[bool, list[str]]:
    """The stress checks (no_crash, not_truncated, min_words), tool_called, and every standard check from benchmark.py."""
    lines = []
    for c in query["checks"]:
        if c["type"] == "no_crash":
            lines.append(f"{'FAIL' if error else 'PASS'}: run finished without crashing")
        elif c["type"] == "not_truncated":
            lines.append(f"{'FAIL' if truncated else 'PASS'}: answer was not cut off by max_tokens")
        elif c["type"] == "min_words":
            n = len(answer.split())
            lines.append(f"{'PASS' if n >= c['value'] else 'FAIL'}: answer has {n} words (needs {c['value']})")
        elif c["type"] == "any_of" and not error:  # passes if any one of its checks passes
            ok = any(evaluate({**query, "checks": [sub]}, answer, tools_used, notes_dir)[0] for sub in c["checks"])
            lines.append(f"{'PASS' if ok else 'FAIL'}: {c['desc']}")
        elif c["type"] == "tool_called" and not error:
            ok = any(_is_call(t, c["tool"], c.get("args", {})) for t in trace or [])
            lines.append(f"{'PASS' if ok else 'FAIL'}: called {c['tool']}({', '.join(f'{k}={v!r}' for k, v in c.get('args', {}).items())})")
    others = [c for c in query["checks"] if c["type"] not in ("no_crash", "not_truncated", "min_words", "any_of", "tool_called")]
    if others or (error and any(c["type"] in ("any_of", "tool_called") for c in query["checks"])):
        if error:
            lines.append("FAIL: run crashed, other checks not run")
        elif others:
            lines += evaluate({**query, "checks": others}, answer, tools_used, notes_dir)[1]
    return all(line.startswith("PASS") for line in lines), lines


def run_one(fw: str, query: dict[str, Any], model: str, fake: bool, repeat: int = 1, api_key: str | None = None,
            on_start: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Run one framework on one query. Stores the raw facts; every metric is derived later (derive).
    on_start gets a record that fills up while the run is going on, for the live view."""
    run_id = uuid.uuid4().hex
    if fake:
        FAKE_RUNS.add(run_id)
    notes_dir = Path(tempfile.mkdtemp(prefix=f"diff_{fw}_"))
    shutil.copytree(FIXTURES, notes_dir, dirs_exist_ok=True)
    trace: list[dict[str, Any]] = []
    kit = PACK.toolkit() if PACK and "pack" in query else BUILT_IN
    answer, error = "", None
    live: dict[str, Any] = {"framework": fw, "query_id": query["id"], "repeat": repeat, "started": time.time(), "ended": None,
                            "trace": trace, "requests": CAPTURES.setdefault(run_id, [])}
    if on_start:
        on_start(live)
    started, t0 = time.time(), time.perf_counter()
    if not _installed(FRAMEWORKS[fw]["module"]):
        error = f"{FRAMEWORKS[fw]['package']} is not installed"
    else:
        try:
            answer = RUNNERS[fw](query["text"], model, f"http://127.0.0.1:{PORT}/proxy/{run_id}",
                                 "fake-key" if fake else api_key, notes_dir, trace,
                                 bool(query.get("raise_tool_errors")), kit) or ""
        except Exception as exc:  # noqa: BLE001 - one framework failing must not stop the experiment
            error = _hide_key(f"{type(exc).__name__}: {exc}", api_key)[:800]
    wall_ms = (time.perf_counter() - t0) * 1000
    ended = live["ended"] = time.time()
    time.sleep(0.05)  # let the proxy finish recording the last streamed response
    requests = CAPTURES.pop(run_id, [])
    for c in requests:
        if c.get("error"):
            c["error"] = _hide_key(c["error"], api_key)
    FAKE_RUNS.discard(run_id)
    api_errors = [c["error"] for c in requests if _is_llm_call(c) and c.get("error")]
    if api_errors and not error:
        error = "API error: " + api_errors[0][:600]
    tools_used = [t["name"] for t in trace if t["type"] == "tool_call"]
    truncated = any(c.get("stop_reason") == "max_tokens" for c in requests if _is_llm_call(c))
    correct, checks = evaluate_run(query, answer, tools_used, notes_dir, error, truncated, trace)
    shutil.rmtree(notes_dir, ignore_errors=True)
    return {"framework": fw, "query_id": query["id"], "repeat": repeat, "model": model, "answer": answer, "error": error,
            "correct": correct, "checks": checks, "started": started, "ended": ended, "wall_ms": round(wall_ms, 1),
            "tools_used": tools_used, "trace": trace, "requests": requests}


def can_rescore(query: dict[str, Any]) -> bool:
    """False if a check reads notes written during the run (gone now) or depends on the day of the run."""
    return not any(c["type"].startswith("note_") or fill(json.dumps(c)) != json.dumps(c) for c in query["checks"])


def _asked(run: dict[str, Any], query: dict[str, Any]) -> bool:
    """Was this run really asked this question? Older result files use the same ids for other questions."""
    first = _first_request(run)
    messages = (first or {}).get("body", {}).get("messages") or []
    return bool(messages) and query["text"] in _content_text(messages[0].get("content"))


def rescore_file(path: Path) -> None:
    """Re-check every saved answer against the current checks in queries.json / stress_queries.json.
    No API calls: it reuses the stored answer, tools, requests and error. A copy of the old file is kept as .bak.
    Runs that can no longer be checked (see can_rescore) or that asked a different question are left as they were."""
    data = json.loads(path.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in ALL_QUERIES}
    changed = kept = 0
    for r in data["runs"]:
        q = by_id.get(r["query_id"])
        if q is None or not can_rescore(q) or not _asked(r, q):
            kept += 1
            continue
        truncated = any(c.get("stop_reason") == "max_tokens" for c in r.get("requests") or [] if _is_llm_call(c))
        correct, checks = evaluate_run(q, r.get("answer") or "", r.get("tools_used") or [], FIXTURES, r.get("error"),
                                       truncated, r.get("trace"))
        if correct != r.get("correct"):
            changed += 1
            print(f"  {r['framework']:<16} Q{r['query_id']} run {r.get('repeat', 1)}: "
                  f"{'correct' if r.get('correct') else 'wrong'} -> {'correct' if correct else 'wrong'}")
        r["correct"], r["checks"] = correct, checks
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    data["rescored_at"] = datetime.now().isoformat(timespec="seconds")
    write_safely(path, json.dumps(data, indent=1, default=str))
    print(f"{path.name}: {changed} results changed, {kept} left as they were. Old file kept as {backup.name}")


def _tool_results_seen(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool results exactly as the model received them, in order (from the last request's full history)."""
    last = next((c for c in reversed(requests) if _is_llm_call(c) and isinstance(c.get("body"), dict)), None)
    out: list[dict[str, Any]] = []
    for m in (last or {}).get("body", {}).get("messages") or []:
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                c = b.get("content")
                text = c if isinstance(c, str) else _content_text(c) if isinstance(c, list) else json.dumps(c)
                out.append({"content": (text or "")[:400], "is_error": bool(b.get("is_error"))})
    return out


def derive(run: dict[str, Any]) -> dict[str, Any]:
    """Every metric for one run, computed from the recorded requests and tool trace.

    Time split: wall = LLM time (messages calls) + other API calls + tool time + framework time.
    Framework time = setup (start of run to first request) + time between and after calls."""
    reqs = run.get("requests") or []
    calls = [c for c in reqs if _is_llm_call(c)]
    other = [c for c in reqs if not _is_llm_call(c)]
    has_trace = run.get("trace") is not None
    tools = [t for t in run.get("trace") or [] if t.get("type") == "tool_call"]

    def tok(k: str) -> int:
        return sum(c.get(k) or 0 for c in calls)

    inp, out, cr, cw = tok("input_tokens"), tok("output_tokens"), tok("cache_read_tokens"), tok("cache_write_tokens")
    first = calls[0] if calls else {}
    wall = run["wall_ms"]
    llm_ms = sum(c.get("latency_ms") or 0 for c in calls)
    other_ms = sum(c.get("latency_ms") or 0 for c in other)
    tool_ms = sum(t["duration_ms"] for t in tools) if has_trace else run.get("tool_ms", 0)
    framework_ms = max(0.0, wall - llm_ms - other_ms - tool_ms)
    setup = (reqs[0]["t0"] - run["started"]) * 1000 if reqs and reqs[0].get("t0") and run.get("started") else None
    setup = min(max(setup, 0.0), framework_ms) if setup is not None else None
    model = run.get("model", "")
    last_messages = (calls[-1].get("body") or {}).get("messages") or [] if calls and isinstance(calls[-1].get("body"), dict) else []
    sent_back = sum(isinstance(b, dict) and b.get("type") in THINKING for m in last_messages if m.get("role") == "assistant"
                    for b in (m["content"] if isinstance(m.get("content"), list) else []))
    counted = bool(calls) and all("thinking_blocks" in c for c in calls)  # not recorded before 30 December 2026
    return {
        "thinking_received": sum(c["thinking_blocks"] for c in calls[:-1]) if counted else None, "thinking_sent_back": sent_back,
        "first_call_cache_read_tokens": first.get("cache_read_tokens") or 0,
        "llm_calls": len(calls), "other_api_calls": len(other), "other_paths": sorted({c["path"] for c in other}),
        "tool_calls": len(tools) if has_trace else len(run.get("tools_used", [])),
        "tool_errors": sum(1 for t in tools if t["is_error"]),
        "input_tokens": inp, "output_tokens": out, "cache_read_tokens": cr, "cache_write_tokens": cw,
        "prompt_tokens": inp + cr + cw,  # everything the model read, cached or not
        "first_call_prompt_tokens": sum(first.get(k) or 0 for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")),
        "cost_usd": round(cost_usd(model, inp, out, cr, cw), 6) if model in MODELS else run.get("cost_usd", 0),
        "llm_ms": round(llm_ms, 1), "other_api_ms": round(other_ms, 1), "tool_ms": round(tool_ms, 3),
        "framework_ms": round(framework_ms, 1),
        "setup_ms": round(setup, 1) if setup is not None else None,
        "between_ms": round(framework_ms - setup, 1) if setup is not None else None,
        "tool_results_seen": _tool_results_seen(reqs),
        "truncated": any(c.get("stop_reason") == "max_tokens" for c in calls),
        "max_tokens_sent": (first.get("body") or {}).get("max_tokens") if isinstance(first.get("body"), dict) else None,
        "answer_words": len((run.get("answer") or "").split()),
        "tool_raised": sum(1 for t in tools if t.get("raised")),
    }


def stages(run: dict[str, Any], now: float | None = None) -> list[dict[str, Any]]:
    """What happened in one run, step by step, with times in ms from its start. Works while the run is going on.

    Kinds: setup, model, other_api, tool, framework (any time not covered by the others)."""
    start, requests = run.get("started"), list(run.get("requests") or [])
    if not start or any(c.get("t0") is None for c in requests):
        return []
    going = not run.get("ended")
    stop = run.get("ended") or now or time.time()
    events = [("model", "Model", c["t0"], c.get("t1")) if _is_llm_call(c)
              else ("other_api", c["path"].split("?")[0].rsplit("/", 1)[-1], c["t0"], c.get("t1")) for c in requests]
    ends = [c.get("t1") for c in requests if _is_llm_call(c)]
    tools: list[dict[str, Any]] = []
    for t in list(run.get("trace") or []):
        if t.get("type") != "tool_call":
            continue
        turn = t.get("turn") or 0
        if t.get("t0"):
            tools.append(t)
        elif 0 < turn <= len(ends) and ends[turn - 1]:  # older results: right after that turn's model call
            before = sum(x["duration_ms"] for x in tools if x.get("turn") == turn)
            tools.append({**t, "t0": ends[turn - 1] + before / 1000})
    events += [("tool", t["name"], t["t0"], t["t0"] + t["duration_ms"] / 1000) for t in tools]
    out: list[dict[str, Any]] = []

    def add(kind: str, label: str, t0: float, t1: float, running: bool = False) -> None:
        out.append({"kind": kind, "label": label, "start_ms": round((t0 - start) * 1000, 2),
                    "ms": round(max(0.0, t1 - t0) * 1000, 2), "running": running})

    done_until = start
    for kind, label, t0, t1 in sorted(events, key=lambda e: e[2]):
        if t0 > done_until:
            add("framework" if out else "setup", "Framework code" if out else "Setup", done_until, t0)
        add(kind, label, t0, t1 or stop, going and t1 is None)
        done_until = max(done_until, t1 or stop)
    if stop <= done_until:
        return out
    if not events:
        add("setup", "Setup", start, stop, going)
        return out
    # Tools are recorded when they finish, so a tool the model asked for that isn't recorded yet is running now.
    last: dict[str, Any] = next((c for c in reversed(requests) if _is_llm_call(c)), {})
    waiting = list(last.get("tool_requests") or []) if going else []
    for t in tools:
        if t["t0"] >= (last.get("t1") or stop) and t["name"] in waiting:
            waiting.remove(t["name"])
    add("tool" if waiting else "framework", ", ".join(waiting) or "Framework code", done_until, stop, going)
    return out


# ===================================================================== what each framework added


def _system_text(body: dict[str, Any]) -> str:
    s = body.get("system")
    if isinstance(s, list):
        return "\n".join(b.get("text", "") for b in s if isinstance(b, dict))
    return s or ""


def _content_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content or ""


def _tools(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for t in body.get("tools") or []:
        if isinstance(t, dict):
            out[t.get("name", "?")] = {k: v for k, v in t.items() if k != "name"}
    return out


def _segments(base: str, other: str) -> list[list[str]]:
    """Word-level diff of base -> other as [op, text] pairs: same / added / removed."""
    a, b = re.findall(r"\s+|[^\s]+", base), re.findall(r"\s+|[^\s]+", other)
    out: list[list[str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(["same", "".join(a[i1:i2])])
        if op in ("delete", "replace"):
            out.append(["removed", "".join(a[i1:i2])])
        if op in ("insert", "replace"):
            out.append(["added", "".join(b[j1:j2])])
    return out


def _first_request(run: dict[str, Any]) -> dict[str, Any] | None:
    return next((c for c in run["requests"] if _is_llm_call(c) and isinstance(c.get("body"), dict)), None)


P95_MIN_RUNS = 20  # with fewer runs, the 95th percentile is just the slowest one


def _cost_per_1k(rows: list[dict[str, Any]], model: str) -> dict[str, float] | None:
    """Average dollars per 1,000 runs, split by what was paid for."""
    if not rows or model not in MODELS:
        return None
    price: dict[str, Any] = MODELS[model]
    kinds = {"input": "input_tokens", "cache_write": "cache_write_tokens", "cache_read": "cache_read_tokens", "output": "output_tokens"}
    tokens = {kind: statistics.fmean(x[key] for x in rows) for kind, key in kinds.items()}
    cost = {kind: tokens[kind] * price[kind] / 1000 for kind in kinds}
    prompt = tokens["input"] + tokens["cache_write"] + tokens["cache_read"]
    # Text the first request read from the cache was put there by an earlier run. Alone, this run would have had to save it.
    borrowed = statistics.fmean(x["first_call_cache_read_tokens"] for x in rows)
    return {**{k: round(v, 6) for k, v in cost.items()}, "total": round(sum(cost.values()), 6),
            "fresh_cache": round(sum(cost.values()) + borrowed * (price["cache_write"] - price["cache_read"]) / 1000, 6),
            "without_cache": round((prompt * price["input"] + tokens["output"] * price["output"]) / 1000, 6)}


def tool_list(definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool definitions in a form that is easy to show: name, description and inputs."""

    def kind(schema: dict[str, Any]) -> str:
        if schema.get("enum"):
            return " or ".join(str(v) for v in schema["enum"])
        if schema.get("anyOf"):
            return " or ".join(kind(s) for s in schema["anyOf"])
        found = schema.get("type", "any")
        return " or ".join(found) if isinstance(found, list) else str(found)

    out = []
    for d in definitions:
        schema = d.get("input_schema") or {}
        out.append({"name": d.get("name", "?"), "description": d.get("description") or "", "inputs": [
            {"name": name, "type": kind(s), "required": name in schema.get("required", []), "description": s.get("description") or ""}
            for name, s in (schema.get("properties") or {}).items()]})
    return out


def tool_usage(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """For every tool: how often it ran, how long it took, and which frameworks really sent it to the model."""
    sent: dict[str, list[str]] = {}
    for fw in FRAMEWORKS:
        first = next((c for r in runs if r["framework"] == fw and (c := _first_request(r))), None)
        for name in _tools(first["body"]) if first else {}:
            sent.setdefault(name, []).append(fw)
    calls: dict[str, list[dict[str, Any]]] = {name: [] for name in sent}
    for r in runs:
        for t in r.get("trace") or []:
            if t.get("type") == "tool_call":
                calls.setdefault(t["name"], []).append(t)
    return {name: {"calls": len(ts), "errors": sum(bool(t["is_error"]) for t in ts),
                   "p50_ms": round(statistics.median(t["duration_ms"] for t in ts), 3) if ts else None,
                   "sent_by": sent.get(name, [])} for name, ts in calls.items()}


STAGES = {"setup": "setup_ms", "model": "llm_ms", "other_api": "other_api_ms", "tool": "tool_ms", "framework": "between_ms", "total": "wall_ms"}


def _stage_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
    """p50, p95 and share of the total time for each stage of a run."""
    if not rows:
        return None
    total = sum(x["wall_ms"] for x in rows)
    out = {}
    for stage, key in STAGES.items():
        values = sorted(x[key] for x in rows if x.get(key) is not None)
        out[stage] = {"p50": round(statistics.median(values), 3) if values else None,
                      "p95": round(_pct(values, 95), 3) if len(values) >= P95_MIN_RUNS else None,
                      "share": round(100 * sum(values) / total, 1) if values and total else None}
    return out


MARGIN_MIN_QUESTIONS = 10


def _versus(rows: list[dict[str, Any]], base: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    """Average difference from the plain loop on the same questions, with a 95% range (paired bootstrap over questions)."""

    def by_question(xs: list[dict[str, Any]]) -> dict[int, float]:
        found: dict[int, list[float]] = {}
        for x in xs:
            found.setdefault(x["query_id"], []).append(x[key])
        return {q: statistics.fmean(v) for q, v in found.items()}

    mine, plain = by_question(rows), by_question(base)
    gaps = [mine[q] - plain[q] for q in mine if q in plain]
    if len(gaps) < MARGIN_MIN_QUESTIONS:
        return None
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(gaps, k=len(gaps))) for _ in range(2000))
    low, high = means[50], means[-51]
    return {"diff": round(statistics.fmean(gaps), 7), "low": round(low, 7), "high": round(high, 7), "clear": low > 0 or high < 0}


def analyze(runs: list[dict[str, Any]], queries: list[dict[str, Any]] | None = None, margins: bool = True) -> dict[str, Any]:
    queries = queries or QUERIES
    rows = []
    seen: set[str] = set()
    for r in runs:  # runs are stored in the order they ran; a framework's first run pays its start-up cost
        rows.append({**{k: r.get(k) for k in ("framework", "query_id", "answer", "error", "correct", "checks",
                                               "wall_ms", "tools_used")}, "repeat": r.get("repeat", 1),
                     "failure": failure(r), **derive(r), "cold": r["framework"] not in seen, "request_count": len(r.get("requests") or [])})
        seen.add(r["framework"])
    by_fw: dict[str, list[dict[str, Any]]] = {fw: [r for r in runs if r["framework"] == fw] for fw in FRAMEWORKS}
    rows_fw = {fw: [x for x in rows if x["framework"] == fw] for fw in FRAMEWORKS}

    def avg(xs: list[dict[str, Any]], k: str) -> float | None:
        vals = [x[k] for x in xs if x.get(k) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    metrics: dict[str, Any] = {}
    for fw, rs in rows_fw.items():
        ok = [x for x in rs if not x["error"]]
        warm = [x for x in ok if not x["cold"]]
        cold = next((x for x in rs if x["cold"] and not x["error"]), None)
        walls = sorted(x["wall_ms"] for x in warm)
        prompt_total = sum(x["prompt_tokens"] for x in ok)
        metrics[fw] = {
            "runs": len(rs), "errors": len(rs) - len(ok), "correct": sum(bool(x["correct"]) for x in rs),
            "wrong_queries": sorted({x["query_id"] for x in rs if not x["correct"]}),
            "error_queries": sorted({x["query_id"] for x in rs if x["error"]}),
            "avg_llm_calls": avg(ok, "llm_calls"), "avg_tool_calls": avg(ok, "tool_calls"),
            "tool_errors": sum(x["tool_errors"] for x in rs),
            "other_api_calls": sum(x["other_api_calls"] for x in rs),
            "other_paths": sorted({p for x in rs for p in x["other_paths"]}),
            "avg_prompt_tokens": avg(ok, "prompt_tokens"), "avg_first_call_prompt_tokens": avg(ok, "first_call_prompt_tokens"),
            "avg_output_tokens": avg(ok, "output_tokens"),
            "cache_share": round(100 * sum(x["cache_read_tokens"] + x["cache_write_tokens"] for x in ok) / prompt_total, 1)
            if prompt_total else 0,
            "total_cost_usd": round(sum(x["cost_usd"] for x in rs), 6), "avg_cost_usd": avg(ok, "cost_usd"),
            "warm_runs": len(warm),
            "success_rate": round(100 * sum(bool(x["correct"]) for x in rs) / len(rs), 1) if rs else None,
            "p95_wall_ms": round(_pct(walls, 95), 1) if len(walls) >= P95_MIN_RUNS else None,
            "cost_per_1k": _cost_per_1k(ok, by_fw[fw][0].get("model", "") if by_fw[fw] else ""),
            "median_wall_ms": round(statistics.median(walls), 1) if walls else None,
            "min_wall_ms": walls[0] if walls else None, "max_wall_ms": walls[-1] if walls else None,
            "avg_wall_ms": avg(warm, "wall_ms"),
            "breakdown": {k: avg(warm, k) for k in ("llm_ms", "other_api_ms", "tool_ms", "framework_ms", "setup_ms", "between_ms")},
            "stages": _stage_stats(warm),
            "cost_per_1k_correct": round(1000 * sum(x["cost_usd"] for x in rs) / right, 6) if (right := sum(bool(x["correct"]) for x in rs)) else None,
            "thinking_received": sum(x["thinking_received"] for x in rs) if rs and all(x["thinking_received"] is not None for x in rs) else None,
            "thinking_sent_back": sum(x["thinking_sent_back"] for x in rs),
            "cold_query_id": cold["query_id"] if cold else None,
            "cold_wall_ms": cold["wall_ms"] if cold else None,
            "cold_framework_ms": cold["framework_ms"] if cold else None,
            "cold_setup_ms": cold["setup_ms"] if cold else None,
            "truncated_runs": sum(bool(x["truncated"]) for x in rs),
            "avg_answer_words": avg(ok, "answer_words"),
            "max_tokens_sent": next((x["max_tokens_sent"] for x in rs if x["max_tokens_sent"] is not None), None),
            "tool_raised": sum(x["tool_raised"] for x in rs),
        }

    # compared with the plain loop on the same query
    def key(x: dict[str, Any]) -> tuple[int, int]:  # same query, same round
        return x["query_id"], x["repeat"]

    usable = {fw: [x for x in rs if not x["error"] and not x["cold"]] for fw, rs in rows_fw.items()}
    for fw in FRAMEWORKS:
        pair = {k: _versus(usable[fw], usable["plain"], k) for k in ("wall_ms", "cost_usd")} if margins and fw != "plain" else {}
        metrics[fw]["vs_plain"] = pair if pair and all(pair.values()) else None
    base = {key(x): x for x in rows_fw["plain"] if not x["error"]}
    for fw, rs in rows_fw.items():
        pairs = [x for x in rs if not x["error"] and key(x) in base]
        metrics[fw]["extra_first_call_tokens"] = round(sum(x["first_call_prompt_tokens"] - base[key(x)]["first_call_prompt_tokens"] for x in pairs) / len(pairs), 1) if pairs else None
        metrics[fw]["extra_prompt_tokens_per_run"] = round(sum(x["prompt_tokens"] - base[key(x)]["prompt_tokens"] for x in pairs) / len(pairs), 1) if pairs else None

    # what the model was told when a tool failed
    error_handling: dict[str, Any] = {}
    for fw, rs in by_fw.items():
        examples = []
        for r in rs:
            ran = [t for t in r.get("trace") or [] if t.get("type") == "tool_call"]
            seen_results = _tool_results_seen(r.get("requests") or [])
            for i, t in enumerate(ran):
                if t["is_error"]:
                    got = seen_results[i] if i < len(seen_results) else None
                    examples.append({"query_id": r["query_id"], "tool": t["name"], "tool_output": t["output"][:300],
                                     "raised": bool(t.get("raised")), "stopped": bool(t.get("raised") and r["error"] and got is None),
                                     "model_saw": got["content"] if got else None,
                                     "flagged": got["is_error"] if got else None,
                                     # "error: msg" (caught) or "ValueError: msg" (raised): look for msg itself
                                     "message_passed": got is not None and t["output"].split(": ", 1)[-1][:30] in got["content"]})
        distinct = list({(e["query_id"], e["tool"], str(e["model_saw"])): e for e in examples}.values())
        error_handling[fw] = {"count": len(examples), "examples": distinct[:6], "raised": sum(e["raised"] for e in examples),
                              "stopped": sum(e["stopped"] for e in examples),
                              "message_passed": sum(e["message_passed"] for e in examples),
                              "flagged": sum(bool(e["flagged"]) for e in examples)}

    per_query = []
    for q in queries:
        row: dict[str, Any] = {"query_id": q["id"], "text": q["text"], "expected": q["expected"],
                               "expected_tools": q["expected_tools"], "stress": q.get("stress")}
        for fw in FRAMEWORKS:
            xs = [y for y in rows_fw[fw] if y["query_id"] == q["id"]]
            ok = [y for y in xs if not y["error"]]
            row[fw] = None if not xs else {
                "runs": len(xs), "correct": sum(bool(y["correct"]) for y in xs), "crashed": sum(bool(y["error"]) for y in xs),
                "truncated": sum(bool(y["truncated"]) for y in xs),
                "median_wall_ms": round(statistics.median([y["wall_ms"] for y in xs]), 1),
                **{k: avg(ok, k) for k in ("llm_calls", "tool_calls", "prompt_tokens", "output_tokens", "answer_words", "cost_usd")},
                "tools_used": sorted({t for y in xs for t in y["tools_used"]}),
                "repeats": [{"repeat": y["repeat"], "correct": y["correct"], "error": y["error"], "truncated": y["truncated"],
                             "wall_ms": y["wall_ms"], "answer_words": y["answer_words"]} for y in xs],
                "errors": sorted({y["error"][:200] for y in xs if y["error"]}),
            }
        per_query.append(row)

    # request contents: compare each framework's first request with the plain loop's, query by query
    def firsts(fw: str) -> dict[int, dict[str, Any]]:
        return {r["query_id"]: req for r in by_fw[fw] if (req := _first_request(r))}

    plain_firsts = firsts("plain")
    adds: dict[str, Any] = {}
    for fw in FRAMEWORKS:
        mine = firsts(fw)
        common = [q for q in mine if q in plain_firsts]
        if not mine:
            adds[fw] = None
            continue
        qid = common[0] if common else next(iter(mine))
        req, ref = mine[qid], plain_firsts.get(qid)
        body, ref_body = req["body"], (ref or {}).get("body") or {}
        query_text = next((q["text"] for q in [*queries, *ALL_QUERIES] if q["id"] == qid), "")
        user0 = _content_text((body.get("messages") or [{}])[0].get("content"))
        systems = {_system_text(r["body"]) for r in mine.values()}
        params = {k: v for k, v in body.items() if k not in ("messages", "system", "tools")}
        ref_params = {k: v for k, v in ref_body.items() if k not in ("messages", "system", "tools")}
        tools, ref_tools = _tools(body), _tools(ref_body)
        tool_rows: list[dict[str, Any]] = []
        for name in sorted(set(tools) | set(ref_tools)):
            a, b = ref_tools.get(name), tools.get(name)
            if a is None or b is None:
                tool_rows.append({"name": name, "status": "added" if a is None else "missing", "plain": a, "this": b})
            elif a != b:
                tool_rows.append({"name": name, "status": "changed", "plain": a, "this": b,
                                  "description_changed": a.get("description") != b.get("description"),
                                  "schema_changed": a.get("input_schema") != b.get("input_schema"),
                                  "extra_keys": sorted(set(b) - set(a))})
        headers, ref_headers = req.get("headers", {}), (ref or {}).get("headers", {})
        interesting = re.compile(r"anthropic.*|user-agent|x-stainless-package-version|x-stainless-lang")
        adds[fw] = {
            "query_id": qid,
            "system": _system_text(body), "system_chars": len(_system_text(body)),
            "system_segments": _segments(_system_text(ref_body) or SYSTEM_PROMPT, _system_text(body)),
            "system_varies_by_query": len(systems) > 1,
            "user_message": user0, "user_segments": _segments(query_text, user0),
            "messages_in_first_request": len(body.get("messages") or []),
            "params": params,
            "param_diff": [{"key": k, "plain": ref_params.get(k), "this": params.get(k)}
                           for k in sorted(set(params) | set(ref_params))
                           if k != "model" and ref_params.get(k) != params.get(k)],
            "tool_count": len(tools), "tool_diff": tool_rows,
            "header_diff": [{"key": k, "plain": ref_headers.get(k), "this": headers.get(k)}
                            for k in sorted(set(headers) | set(ref_headers))
                            if interesting.fullmatch(k.lower()) and ref_headers.get(k) != headers.get(k)],
            "streamed": bool(req.get("streamed")),
            "endpoint": req["path"],
        }
    return {"metrics": metrics, "adds": adds, "rows": rows, "per_query": per_query, "error_handling": error_handling,
            "tool_usage": tool_usage(runs)}


# ===================================================================== experiments


def rotated(turn: int) -> list[str]:
    """The frameworks, starting one further each time, so none is always first or last."""
    names = list(FRAMEWORKS)
    shift = turn % len(names)
    return names[shift:] + names[:shift]


def environment() -> dict[str, Any]:
    """Saved with every result, so a run can be repeated with the same versions."""
    return {"python": platform.python_version(), "system": f"{platform.system()} {platform.release()} {platform.machine()}",
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}


class DiffExperiment:
    def __init__(self, model: str, fake: bool, suite: str = "standard", repeats: int = 1, api_key: str | None = None,
                 max_usd: float | None = None) -> None:
        self.id = f"diff_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{suite}_{model}{'_fake' if fake else ''}"
        self.model, self.fake, self.suite, self.repeats = model, fake, suite, repeats
        self.status = "running"
        self.error: str | None = None
        self.max_usd, self.spent_usd, self.stop_asked = None if fake else max_usd, 0.0, False
        self.stopped_because: str | None = None
        self.startup_ms: dict[str, float | None] = {}
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: str | None = None
        self.runs: list[dict[str, Any]] = []
        self.total = len(SUITES[suite]) * len(FRAMEWORKS) * repeats
        self.current = ""
        self.live: dict[str, Any] | None = None  # the run that is going on now
        self._api_key = api_key  # not part of meta(), so it is never saved
        # Saved with the results, so they can be opened later without the pack.
        self.custom = {"pack": PACK.name, "queries": PACK.questions} if PACK and suite == "custom" else {}

    def meta(self) -> dict[str, Any]:
        return {"id": self.id, "model": self.model, "model_label": MODELS[self.model]["label"], "fake": self.fake,
                "status": self.status, "error": self.error, "started_at": self.started_at,
                "finished_at": self.finished_at, "done": len(self.runs), "total": self.total,
                "max_usd": self.max_usd, "spent_usd": round(self.spent_usd, 6), "stopped_because": self.stopped_because,
                "startup_ms": self.startup_ms, "current": self.current, "frameworks": framework_info(), "suite": self.suite, "repeats": self.repeats,
                **self.custom}

    def save(self) -> None:
        RESULTS_DIR.mkdir(exist_ok=True)
        write_safely(RESULTS_DIR / f"{self.id}.json",
                     json.dumps({**self.meta(), "environment": environment(), "runs": self.runs}, indent=1, default=str))

    def run(self) -> None:
        try:
            if not self.fake:  # takes up to a minute, and no time in a dry run is real anyway
                self.current = "measuring how long each framework takes to load (once, up to a minute)"
                self.startup_ms = startup_times()
            for repeat in range(1, self.repeats + 1):  # whole rounds, so slow periods hit every framework alike
                for n, query in enumerate(SUITES[self.suite]):
                    for fw in rotated(n + repeat - 1):  # one at a time, so frameworks never share the event loop or globals
                        self.stopped_because = stop_reason(self.stop_asked, self.spent_usd, self.max_usd)
                        if self.stopped_because:
                            return
                        self.current = f"run {repeat} · {FRAMEWORKS[fw]['label']} · Q{query['id']}"
                        self.runs.append(run_one(fw, query, self.model, self.fake, repeat, self._api_key,
                                                 lambda live: setattr(self, "live", live)))
                        self.live = None
                        self.spent_usd += derive(self.runs[-1])["cost_usd"]
                    self.save()
        except Exception as exc:  # noqa: BLE001 - shown on the page and saved with the results
            self.error = _hide_key(f"{type(exc).__name__}: {exc}", self._api_key)
        finally:
            self.current, self.live = "", None
            self.finished_at = datetime.now().isoformat(timespec="seconds")
            self.status = "failed" if self.error else "stopped" if self.stopped_because else "finished"
            self.save()


EXPERIMENTS: dict[str, DiffExperiment] = {}
DEFAULT_FAKE = False


def framework_info() -> dict[str, Any]:
    return {k: {"label": f["label"], "how": f["how"], "package": f["package"],
                "version": _version(f["package"]), "installed": _installed(f["module"])}
            for k, f in FRAMEWORKS.items()}


def _load(exp_id: str) -> dict[str, Any]:
    if exp_id in EXPERIMENTS:
        e = EXPERIMENTS[exp_id]
        return {**e.meta(), "runs": list(e.runs)}
    path = RESULTS_DIR / f"{Path(exp_id).name}.json"
    if not exp_id.startswith("diff_") or not path.is_file():
        raise HTTPException(404, "experiment not found")
    return mark_interrupted(json.loads(path.read_text(encoding="utf-8")))


class KeyRequest(BaseModel):
    key: str


class StartRequest(BaseModel):
    model: str
    fake: bool = False
    suite: str = "standard"
    repeats: int = Field(1, ge=1, le=5)
    max_usd: float | None = Field(1.0, gt=0, le=1000)  # null: no limit


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "diff.html")


def tool_sets() -> dict[str, list[dict[str, Any]]]:
    built_in = tool_list(BUILT_IN.definitions)
    return {"standard": built_in, "stress": built_in, **({"custom": tool_list(PACK.definitions)} if PACK else {})}


@app.post("/api/key", dependencies=[Depends(local_only)])
async def set_key(req: KeyRequest) -> dict[str, Any]:
    global PAGE_KEY
    key = req.key.strip()
    if not re.fullmatch(r"sk-ant-[A-Za-z0-9_-]+", key):
        raise HTTPException(400, "that does not look like an Anthropic API key; it should start with sk-ant-")
    works = await _key_works(key)
    if works is False:
        raise HTTPException(400, "Anthropic did not accept this key")
    PAGE_KEY = key
    return {"key": key_status(), "checked": bool(works)}


@app.delete("/api/key", dependencies=[Depends(local_only)])
def forget_key() -> dict[str, str]:
    global PAGE_KEY
    PAGE_KEY = None
    return {"key": key_status()}


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {"frameworks": framework_info(), "models": MODELS, "queries": QUERIES, "suites": SUITES, "system_prompt": SYSTEM_PROMPT,
            "tool_sets": tool_sets(), "key": key_status(), "max_turns": MAX_TURNS, "default_fake": DEFAULT_FAKE, "pack": PACK.name if PACK else None,
            "running": next((e.id for e in EXPERIMENTS.values() if e.status == "running"), None)}


@app.post("/api/diff/{exp_id}/stop", dependencies=[Depends(local_only)])
def stop(exp_id: str) -> dict[str, bool]:
    """Ends after the run that is going on now. Everything so far is kept."""
    exp = EXPERIMENTS.get(exp_id)
    if exp is None:
        raise HTTPException(404, "experiment not found in this server")
    if exp.status != "running":
        raise HTTPException(409, "it has already ended")
    exp.stop_asked = True
    return {"stopping": True}


@app.post("/api/diff", dependencies=[Depends(local_only)])
def start(req: StartRequest) -> dict[str, str]:
    if req.model not in MODELS:
        raise HTTPException(400, "unknown model")
    if req.suite not in SUITES:
        raise HTTPException(400, "unknown query set")
    if not req.fake and key_status() == "missing":
        raise HTTPException(400, "no API key: enter one above, or tick Dry run")
    if any(e.status == "running" for e in EXPERIMENTS.values()):
        raise HTTPException(409, "an experiment is already running")
    exp = DiffExperiment(req.model, req.fake, req.suite, req.repeats, None if req.fake else PAGE_KEY, req.max_usd)
    EXPERIMENTS[exp.id] = exp
    threading.Thread(target=exp.run, daemon=True).start()
    return {"id": exp.id}


@app.get("/api/diff/{exp_id}")
def get_diff(exp_id: str) -> JSONResponse:
    data = _load(exp_id)
    runs = data.pop("runs")
    for r in runs:
        r.setdefault("model", data.get("model"))  # older result files stored the model once, not per run
    suite = data.get("suite") or "standard"
    first = next((c for r in runs if r["framework"] == "plain" and (c := _first_request(r))), None)  # the tools as they were then
    tools = tool_list(first["body"].get("tools") or []) if first else tool_sets().get(suite, [])
    return JSONResponse({**data, "suite": suite, "repeats": data.get("repeats") or 1, "tools": tools,
                         "analysis": analyze(runs, data.get("queries") or SUITES[suite], margins=data.get("status") != "running")})


@app.get("/api/diff/{exp_id}/flow")
def get_flow(exp_id: str, query_id: int | None = None, repeat: int = 1) -> dict[str, Any]:
    """One question, step by step, in every framework. Without query_id: the question being run now, or the last one."""
    live = EXPERIMENTS[exp_id].live if exp_id in EXPERIMENTS else None  # read before the runs, so a run that ends now is not missed
    data = _load(exp_id)
    runs, going, now = data["runs"], data.get("status") == "running", time.time()
    queries = data.get("queries") or SUITES[data.get("suite") or "standard"]
    latest = live or (runs[-1] if runs else {"query_id": queries[0]["id"]})
    current = (latest["query_id"], latest.get("repeat", 1))
    shown = current if query_id is None else (query_id, repeat)
    text = next((q["text"] for q in queries if q["id"] == shown[0]), None)
    if text is None:
        raise HTTPException(404, "question not found")
    done = {r["framework"]: r for r in runs if (r["query_id"], r.get("repeat", 1)) == shown}
    lanes = []
    for fw in data.get("frameworks") or FRAMEWORKS:
        lane: dict[str, Any] = {"framework": fw, "status": "waiting" if going else "not run", "ms": None, "stages": []}
        if run := done.get(fw):
            lane.update(status="crashed" if run.get("error") else "correct" if run["correct"] else "wrong", ms=run["wall_ms"], stages=stages(run))
        elif live and live["framework"] == fw and shown == current:
            lane.update(status="running", ms=round(((live["ended"] or now) - live["started"]) * 1000, 1), stages=stages(live, now))
        lanes.append(lane)
    return {"query_id": shown[0], "repeat": shown[1], "text": text, "live": going and shown == current, "lanes": lanes}


@app.get("/api/diff/{exp_id}/requests")
def get_requests(exp_id: str, framework: str, query_id: int, repeat: int = 1) -> dict[str, Any]:
    run = next((r for r in _load(exp_id)["runs"] if r["framework"] == framework and r["query_id"] == query_id
                and r.get("repeat", 1) == repeat), None)
    if run is None:
        raise HTTPException(404, "run not found")
    return {"requests": run["requests"], "trace": run.get("trace"), "started": run.get("started"),
            "ended": run.get("ended"), "wall_ms": run["wall_ms"]}


@app.get("/api/diffs")
def list_diffs() -> list[dict[str, Any]]:
    out = []
    for path in sorted(RESULTS_DIR.glob("diff_*.json"), reverse=True) if RESULTS_DIR.is_dir() else []:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("id") not in EXPERIMENTS:
                d = mark_interrupted(d)
            out.append({k: d.get(k) for k in ("id", "model_label", "fake", "status", "started_at", "done", "total", "suite", "repeats", "pack")})
        except (OSError, ValueError, AttributeError):  # not a readable result file
            continue
    return out


def _open_pack(folder: str) -> None:
    """Load a pack and run its example calls. Stops here if anything is wrong, before any paid run."""
    import check_pack  # imported here because it imports this file

    try:
        pack = tool_pack.load_pack(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            problems = check_pack.check_examples(pack)
    except tool_pack.PackError as exc:
        problems = exc.problems
    if problems:
        sys.exit("\n".join(f"PROBLEM  {p}" for p in problems) + f"\nFor details run:  python check_pack.py {folder}")
    for warning in pack.warnings:
        print(f"WARNING  {warning}")
    set_pack(pack)
    print(f"  Pack {pack.name}: {len(pack.definitions)} tools, {len(pack.questions)} questions")


def main() -> None:
    global DEFAULT_FAKE, PORT
    parser = argparse.ArgumentParser(description="What does each agent framework send to Claude?")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--fake", action="store_true", help="tick 'dry run' by default (no API calls)")
    parser.add_argument("--rescore", metavar="RESULT_FILE", help="re-check a saved result file with the current checks, then exit")
    parser.add_argument("--pack", metavar="FOLDER", help="add your own tools and questions, e.g. packs/shop")
    args = parser.parse_args()
    if args.pack:
        _open_pack(args.pack)
    if args.rescore:
        path = Path(args.rescore)
        rescore_file(path if path.is_file() else RESULTS_DIR / Path(args.rescore).name)
        return
    DEFAULT_FAKE, PORT = args.fake, args.port
    for info in framework_info().values():
        print(f"  {info['label']:<28} {'v' + info['version'] if info['installed'] and info['version'] else 'NOT INSTALLED'}")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
