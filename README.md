# Agent benchmark: plain loop vs LangGraph, and what agent frameworks send to Claude

Two tool-using Claude agents built to the same spec (same model, same 6 tools, same system prompt, same turn limit).
One runs a hand-written loop on the Anthropic SDK; the other runs the same loop as a LangGraph graph.
A local web page runs both on the same queries and compares accuracy, tool calls, LLM calls, tokens, cost,
latency and framework overhead.

## Files

| File | What it does |
|---|---|
| `simple_agent.py` | Plain agent: manual tool-use loop on the Anthropic SDK, plus the 6 tools |
| `langgraph_agent.py` | The same agent as a LangGraph `StateGraph` (tools copied verbatim) |
| `benchmark.py` | FastAPI server: runs experiments, computes metrics, saves results, serves the page |
| `static/index.html` | The benchmark page: setup, live progress, verdict, summary, charts, drill-down |
| `queries.json` | The 10 test queries with expected answers and automatic checks |
| `fixtures/notes/` | Seed notes copied into a fresh notes folder before every run |
| `request_diff.py` | Request diff: a recording proxy, and the same agent in 5 frameworks (port 8002) |
| `static/diff.html` | The request diff page: summary, tokens, latency breakdown, what each framework added, run timelines |
| `stress_queries.json` | 5 stress queries: two long answers and three tools that raise exceptions |
| `requirements-diff.txt` | Extra packages for the request diff (needs Python 3.12 or 3.13) |

Tools: `calculator`, `get_time`, `unit_convert`, `save_note`, `read_note`, `list_notes`.

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Credentials: `ant auth login`, or set `ANTHROPIC_API_KEY` in the terminal that starts the server.
Never commit your key.

## Run

```bash
python benchmark.py            # http://127.0.0.1:8001
python benchmark.py --fake     # dry run with a scripted fake model: free, no API key needed
python simple_agent.py "What is 17.5% of 2,340?"
python langgraph_agent.py "Convert 72 km to miles"
```

Results are saved to `results/` as JSON and CSV (created on first run).

## First result (Claude Haiku 5.5, 10 queries x 3 runs per agent)

Both agents scored 100%, used the same tools and the same tokens; average run 2.61 s vs 2.65 s.
LangGraph's own code overhead was about 8 ms per run (0.3% of run time). This confirms the harness is fair
(identical requests give identical behaviour); it is not yet evidence about frameworks in general, because
the queries are too easy (both at 100%) and the sample is small.

## Request diff: what each framework sends to Claude

`request_diff.py` builds the same agent (same model, prompt, turn limit and 6 tools) in five ways:
the plain loop, LangGraph, CrewAI, Google ADK and Microsoft Agent Framework, each left at its defaults.
Every agent talks to Claude through a local proxy that records the exact requests (API keys are never stored).
The page shows what each framework added to the prompt, tools and settings, where the time went, and what the
model was told when a tool failed.

CrewAI does not install on Python 3.14 yet, so use a separate Python 3.12 environment:

```bash
py -3.12 -m venv .venv312
# Windows:  .venv312\Scripts\activate      macOS/Linux:  source .venv312/bin/activate
pip install -r requirements.txt -r requirements-diff.txt
set ANTHROPIC_API_KEY=...       # CrewAI needs the variable; ant auth login alone is not enough
python request_diff.py          # http://127.0.0.1:8002
python request_diff.py --fake   # dry run: the proxy answers with scripted replies, free
python request_diff.py --rescore results/<file>.json   # re-check saved answers after changing checks
```

Two query sets: **Standard** (the 10 benchmark queries) and **Stress test** (5 queries that hit the defaults),
with 1 to 5 runs per query. Behind company networks that inspect HTTPS, the proxy uses the operating system's
certificates (truststore).

### Results so far (Claude Haiku 5.5)

Standard queries, 1 run each: all five frameworks scored 10/10.

| Framework | Extra prompt tokens per run vs plain | Median run | Notes |
|---|---|---|---|
| LangGraph | +4 | 2.52 s | Requests identical to the plain loop |
| CrewAI | +310 | 4.11 s | Wraps prompt and question in templates; turns on prompt caching; 2 `count_tokens` calls before every model call |
| Google ADK | +239 | 2.12 s | Adds a line to the system prompt; max_tokens 8,192 |
| Agent Framework | +279 | 2.62 s | max_tokens 1,024 |

Stress test, 3 runs per query (after fixing the Q104 check):

| Framework | Correct | What went wrong |
|---|---|---|
| Plain loop | 15/15 | – |
| LangGraph | 15/15 | – |
| CrewAI | 15/15 | Slowest that finished every run (7.4 s median), because of the extra token-counting calls |
| Agent Framework | 9/15 | Default max_tokens 1,024 cut off all 6 long answers (about 380 of 900 words); tool errors reach the model only as "Function failed" |
| Google ADK | 4/15 | A tool that raises an exception ends the whole run (11 crashes), including two unplanned ones where the calculator rejected `^` |

Lesson: framework defaults matter more than framework overhead. Set max_tokens yourself, and catch tool
exceptions in your own tools rather than relying on the framework.

## Next steps

- Harder queries (about 30) that cross tool domains, so accuracy is not at the ceiling.
- Single agent vs multi-agent: add a router + specialists agent and a supervisor + workers agent.
- More runs per query, confidence intervals and paired significance tests.
