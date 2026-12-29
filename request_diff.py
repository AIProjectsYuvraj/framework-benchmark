"""Request diff: what does each agent framework actually send to Claude?

Every agent talks to Claude through a small recording proxy inside this server. The proxy forwards
each call to the Anthropic API unchanged and keeps a copy of the exact request: system prompt,
messages, tool definitions, settings and headers. The page then shows what each framework added
compared with the plain loop.

Frameworks: plain loop, LangGraph, CrewAI, Google ADK, Microsoft Agent Framework.
All get the same model, the same system prompt and the same 6 tools, written the way each
framework's own docs show. Nothing else is configured, so the defaults are what gets measured.

    pip install -r requirements-diff.txt     (Python 3.12 or 3.13; CrewAI does not support 3.14 yet)
    set ANTHROPIC_API_KEY=sk-ant-...         (or: ant auth login)
    python request_diff.py                   then open http://127.0.0.1:8002

    python request_diff.py --fake            dry runs by default: the proxy answers itself, no API calls
    python request_diff.py --pack packs/shop your own tools and questions (see tool_pack.py)

API keys are forwarded to Anthropic but never stored or shown.
"""

import os

# Turn off framework telemetry before any framework is imported: requests should go to Anthropic only.
for _key, _value in {"CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
                     "OTEL_SDK_DISABLED": "true", "ANONYMIZED_TELEMETRY": "false"}.items():
    os.environ.setdefault(_key, _value)

import argparse
import asyncio
import contextlib
import difflib
import importlib.metadata
import importlib.util
import io
import json
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import anthropic
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

import langgraph_agent
import simple_agent
import tool_pack
from benchmark import FAKE_SCRIPTS, FIXTURES, MODELS, QUERIES, RESULTS_DIR, _pct, cost_usd, evaluate, fill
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


# ===================================================================== the same 6 tools, as Python functions
# Frameworks build tool definitions from a function's name, type hints and docstring. Each function
# runs the exact same code as the plain agent (simple_agent.run_tool) and records the call.


def make_tools(notes_dir: Path, trace: list[dict[str, Any]], raise_errors: bool = False) -> list[Callable[..., str]]:
    """raise_errors=False: a failing tool returns "error: ..." text (what the standard suite uses).
    raise_errors=True: a failing tool raises its exception, as ordinary Python code does, so the framework's
    own default error handling decides what happens next (the stress suite)."""

    def call(tool: str, /, **args: Any) -> str:  # positional-only, so a tool argument called `name` can't clash
        t0, started = time.time(), time.perf_counter()
        record = lambda output, is_error: trace.append({  # noqa: E731
            "type": "tool_call", "name": tool, "args": args, "is_error": is_error, "raised": raise_errors and is_error,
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
                                  tools=kit.definitions, run=kit.run, system=kit.system_prompt)


def run_langgraph(task: str, model: str, base_url: str, api_key: str | None, notes_dir: Path, trace: list, raise_errors: bool, kit: Toolkit) -> str:
    client = anthropic.Anthropic(base_url=base_url, api_key=api_key)
    return langgraph_agent.run_agent(task, model=model, client=client, trace=trace, notes_dir=notes_dir,
                                     tools=kit.definitions, run=kit.run, system=kit.system_prompt)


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

    async def go() -> str:
        llm = AnthropicLlm(model=model, client=anthropic.AsyncAnthropic(base_url=base_url, api_key=api_key))
        agent = LlmAgent(name="assistant", model=llm, instruction=kit.system_prompt,
                         tools=kit.functions(notes_dir, trace, raise_errors))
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
    "plain": run_plain, "langgraph": run_langgraph, "crewai": run_crewai,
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


def _parse_response(data: bytes, content_type: str, status: int) -> dict[str, Any]:
    """Usage, stop reason and requested tools from a JSON or streamed (SSE) Messages response."""
    out: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                           "stop_reason": None, "served_by": None, "tool_requests": [], "streamed": False, "error": None}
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
        content = [{"type": "tool_use", "id": f"toolu_fake{uuid.uuid4().hex[:12]}", "name": n, "input": a} for n, a in calls]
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

    start = {**msg, "content": [], "stop_reason": None, "usage": {**msg["usage"], "output_tokens": 1}}
    parts = [ev("message_start", {"message": start})]
    for i, block in enumerate(msg["content"]):
        if block["type"] == "text":
            parts.append(ev("content_block_start", {"index": i, "content_block": {"type": "text", "text": ""}}))
            parts.append(ev("content_block_delta", {"index": i, "delta": {"type": "text_delta", "text": block["text"]}}))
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


@app.api_route("/proxy/{run_id}/{path:path}", methods=["GET", "POST"])
async def proxy(run_id: str, path: str, request: Request) -> Response:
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
    CAPTURES.setdefault(run_id, []).append(entry)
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


def run_one(fw: str, query: dict[str, Any], model: str, fake: bool, repeat: int = 1) -> dict[str, Any]:
    """Run one framework on one query. Stores the raw facts; every metric is derived later (derive)."""
    run_id = uuid.uuid4().hex
    if fake:
        FAKE_RUNS.add(run_id)
    notes_dir = Path(tempfile.mkdtemp(prefix=f"diff_{fw}_"))
    shutil.copytree(FIXTURES, notes_dir, dirs_exist_ok=True)
    trace: list[dict[str, Any]] = []
    kit = PACK.toolkit() if PACK and "pack" in query else BUILT_IN
    answer, error = "", None
    started, t0 = time.time(), time.perf_counter()
    if not _installed(FRAMEWORKS[fw]["module"]):
        error = f"{FRAMEWORKS[fw]['package']} is not installed"
    else:
        try:
            answer = RUNNERS[fw](query["text"], model, f"http://127.0.0.1:{PORT}/proxy/{run_id}",
                                 "fake-key" if fake else None, notes_dir, trace,
                                 bool(query.get("raise_tool_errors")), kit) or ""
        except Exception as exc:  # one framework failing must not stop the experiment
            error = f"{type(exc).__name__}: {exc}"[:800]
    wall_ms = (time.perf_counter() - t0) * 1000
    ended = time.time()
    time.sleep(0.05)  # let the proxy finish recording the last streamed response
    requests = CAPTURES.pop(run_id, [])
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
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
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
    tok = lambda k: sum(c.get(k) or 0 for c in calls)  # noqa: E731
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
    return {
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
    return {**{k: round(v, 6) for k, v in cost.items()}, "total": round(sum(cost.values()), 6),
            "without_cache": round((prompt * price["input"] + tokens["output"] * price["output"]) / 1000, 6)}


def analyze(runs: list[dict[str, Any]], queries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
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
    key = lambda x: (x["query_id"], x["repeat"])  # noqa: E731  (same query, same round)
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
            tools = [t for t in r.get("trace") or [] if t.get("type") == "tool_call"]
            seen_results = _tool_results_seen(r.get("requests") or [])
            for i, t in enumerate(tools):
                if t["is_error"]:
                    got = seen_results[i] if i < len(seen_results) else None
                    examples.append({"query_id": r["query_id"], "tool": t["name"], "tool_output": t["output"][:300],
                                     "raised": bool(t.get("raised")), "model_saw": got["content"] if got else None,
                                     "flagged": got["is_error"] if got else None,
                                     # "error: msg" (caught) or "ValueError: msg" (raised): look for msg itself
                                     "message_passed": bool(got) and t["output"].split(": ", 1)[-1][:30] in got["content"]})
        distinct = list({(e["query_id"], e["tool"], str(e["model_saw"])): e for e in examples}.values())
        error_handling[fw] = {"count": len(examples), "examples": distinct[:6], "raised": sum(e["raised"] for e in examples),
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

    base = firsts("plain")
    adds: dict[str, Any] = {}
    for fw in FRAMEWORKS:
        mine = firsts(fw)
        common = [q for q in mine if q in base]
        if not mine:
            adds[fw] = None
            continue
        qid = common[0] if common else next(iter(mine))
        req, ref = mine[qid], base.get(qid)
        body, ref_body = req["body"], (ref or {}).get("body") or {}
        query_text = next((q["text"] for q in [*queries, *ALL_QUERIES] if q["id"] == qid), "")
        user0 = _content_text((body.get("messages") or [{}])[0].get("content"))
        systems = {_system_text(r["body"]) for r in mine.values()}
        params = {k: v for k, v in body.items() if k not in ("messages", "system", "tools")}
        ref_params = {k: v for k, v in ref_body.items() if k not in ("messages", "system", "tools")}
        tools, ref_tools = _tools(body), _tools(ref_body)
        tool_rows = []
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
        interesting = lambda h: h.startswith("anthropic") or h in ("user-agent", "x-stainless-package-version", "x-stainless-lang")  # noqa: E731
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
                            if interesting(k.lower()) and ref_headers.get(k) != headers.get(k)],
            "streamed": bool(req.get("streamed")),
            "endpoint": req["path"],
        }
    return {"metrics": metrics, "adds": adds, "rows": rows, "per_query": per_query, "error_handling": error_handling}


# ===================================================================== experiments


class DiffExperiment:
    def __init__(self, model: str, fake: bool, suite: str = "standard", repeats: int = 1) -> None:
        self.id = f"diff_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{suite}_{model}{'_fake' if fake else ''}"
        self.model, self.fake, self.suite, self.repeats = model, fake, suite, repeats
        self.status, self.error = "running", None
        self.started_at = datetime.now().isoformat(timespec="seconds")
        self.finished_at: str | None = None
        self.runs: list[dict[str, Any]] = []
        self.total = len(SUITES[suite]) * len(FRAMEWORKS) * repeats
        self.current = ""
        # Saved with the results, so they can be opened later without the pack.
        self.custom = {"pack": PACK.name, "queries": PACK.questions} if PACK and suite == "custom" else {}

    def meta(self) -> dict[str, Any]:
        return {"id": self.id, "model": self.model, "model_label": MODELS[self.model]["label"], "fake": self.fake,
                "status": self.status, "error": self.error, "started_at": self.started_at,
                "finished_at": self.finished_at, "done": len(self.runs), "total": self.total,
                "current": self.current, "frameworks": framework_info(), "suite": self.suite, "repeats": self.repeats,
                **self.custom}

    def save(self) -> None:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"{self.id}.json").write_text(
            json.dumps({**self.meta(), "runs": self.runs}, indent=1, default=str), encoding="utf-8")

    def run(self) -> None:
        try:
            for repeat in range(1, self.repeats + 1):  # whole rounds, so slow periods hit every framework alike
                for query in SUITES[self.suite]:
                    for fw in FRAMEWORKS:  # one at a time, so frameworks never share the event loop or globals
                        self.current = f"run {repeat} · {FRAMEWORKS[fw]['label']} · Q{query['id']}"
                        self.runs.append(run_one(fw, query, self.model, self.fake, repeat))
                    self.save()
            self.status = "finished"
        except Exception as exc:
            self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"
        self.current = ""
        self.finished_at = datetime.now().isoformat(timespec="seconds")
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
    return json.loads(path.read_text(encoding="utf-8"))


class StartRequest(BaseModel):
    model: str
    fake: bool = False
    suite: str = "standard"
    repeats: int = Field(1, ge=1, le=5)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "diff.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {"frameworks": framework_info(), "models": MODELS, "queries": QUERIES, "suites": SUITES, "system_prompt": SYSTEM_PROMPT,
            "tools": simple_agent.TOOLS, "max_turns": MAX_TURNS, "default_fake": DEFAULT_FAKE, "pack": PACK.name if PACK else None,
            "running": next((e.id for e in EXPERIMENTS.values() if e.status == "running"), None)}


@app.post("/api/diff")
def start(req: StartRequest) -> dict[str, str]:
    if req.model not in MODELS:
        raise HTTPException(400, "unknown model")
    if req.suite not in SUITES:
        raise HTTPException(400, "unknown query set")
    if any(e.status == "running" for e in EXPERIMENTS.values()):
        raise HTTPException(409, "an experiment is already running")
    exp = DiffExperiment(req.model, req.fake, req.suite, req.repeats)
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
    return JSONResponse({**data, "suite": suite, "repeats": data.get("repeats") or 1,
                         "analysis": analyze(runs, data.get("queries") or SUITES[suite])})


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
            out.append({k: d.get(k) for k in ("id", "model_label", "fake", "status", "started_at", "done", "total", "suite", "repeats", "pack")})
        except Exception:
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
    for key, info in framework_info().items():
        print(f"  {info['label']:<28} {'v' + info['version'] if info['installed'] and info['version'] else 'NOT INSTALLED'}")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
