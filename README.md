# Framework Benchmark

**What does your agent framework add to every Claude request?**

The same agent, built six ways: a plain loop on the Anthropic SDK, LangGraph, LangGraph with LangChain, CrewAI, Google
ADK and Microsoft Agent Framework. All six get the same model, system prompt, turn limit and tools. Everything else stays at each
framework's defaults.

Every request goes through a local proxy that records it, so you can see what each framework changed, where the
time went, and what the model was told when a tool failed. You run it on your own computer with your own API key.

## What we found

Claude Haiku 5.5, 30 multi-step questions, 2 runs each, 29 December 2026.

| Framework | Success rate | Latency p50 | Latency p95 | Input tokens | Cached input | Output tokens | Cost per 1,000 runs |
|---|---|---|---|---|---|---|---|
| Plain loop | 100% | 4.26 s | 6.66 s | 5,115 | 0% | 509 | $0.77 |
| LangGraph | 100% | 4.28 s | 7.05 s | 5,234 | 0% | 516 | $0.78 |
| CrewAI | 100% | 8.92 s | 12.59 s | 5,684 | 85% | 620 | $0.46 |
| Google ADK | 100% | 4.69 s | 6.37 s | 5,998 | 0% | 504 | $0.85 |
| Microsoft Agent Framework | 100% | 4.80 s | 7.24 s | 5,747 | 0% | 504 | $0.83 |

p50 is the typical run. p95 is a slow one: 95% of runs were faster. Tokens are averages per run.

**LangGraph + LangChain** was added after these runs, so it has no results here yet. It is LangChain's own agent, which runs
on LangGraph. The LangGraph agent in the table calls the Anthropic SDK directly instead.

1. **When tools work and answers are short, the framework doesn't change the answers.** Every framework answered every
   question correctly.
2. **Defaults matter more than framework code.** Framework code took about 1% of run time or less. A low token limit and
   unhandled tool errors broke whole runs.
3. **Set `max_tokens` yourself, and catch errors inside your tools.** Those two steps avoid every stress test failure
   below.
4. **Turn on prompt caching.** It is why CrewAI costs the least while sending more tokens than the plain loop.

### Why CrewAI is the cheapest and the slowest

An agent sends the same instructions and tool definitions again with every model call. CrewAI turns on prompt caching by
default, so 82% of its input was read from the cache, at a tenth of the normal price. Another 3% was being saved to it.
Without caching, the same tokens would cost $0.88 per 1,000 runs, the most of the five. The other frameworks would also
get cheaper with caching on.

It is slower because it makes about two extra `count_tokens` calls for each model call. They added 2.8 seconds per run,
30% of its total. The gaps between the other four come mostly from the model, which varies from run to run.

![Average time per run: CrewAI 9.04 seconds, the other four between 4.46 and 4.95 seconds](docs/time.svg)

### What each framework sends

![Prompt tokens added to the first request: LangGraph 0, CrewAI 200, Google ADK 156, Microsoft Agent Framework 172](docs/tokens.svg)

The plain loop's first request averages 986 prompt tokens.

| Framework | `max_tokens` | What it changed |
|---|---|---|
| Plain loop | 16,000 (our choice) | – |
| LangGraph | 16,000 (our choice) | Nothing |
| CrewAI | 32,000 | Extends the system prompt, wraps the question in a task template, rewrites all 6 tool definitions, turns on prompt caching |
| Google ADK | 8,192 | Adds a line to the system prompt, rewrites 4 tool definitions |
| Microsoft Agent Framework | 1,024 | Rewrites all 6 tool definitions |

The LangGraph agent calls the Anthropic SDK directly inside its nodes, so it sends exactly what we wrote.

### When things go wrong

Five stress questions: two that need long answers and three where a tool raises an exception. One run each, on
23 December 2026.

| Framework | Correct | What happened |
|---|---|---|
| Plain loop | 5/5 | |
| LangGraph | 5/5 | |
| CrewAI | 5/5 | The model sees the error message, but it isn't marked as an error |
| Microsoft Agent Framework | 3/5 | Both long answers were cut off at 1,024 tokens. For tool errors, the model sees only "Function failed" |
| Google ADK | 1/5 | An exception in a tool ends the whole run. One crash was unplanned: the model typed `^` into the calculator |

The plain loop and LangGraph agents catch tool errors in our own code. The other three rely on the framework, which
is what this test compares. An earlier run with 3 repeats showed the same pattern: 15/15, 15/15, 15/15, 9/15 and 4/15,
in the order of the table.

Hidden errors reach your users. In the [example shop](packs/shop), we asked about an order that doesn't exist. Microsoft
Agent Framework hid the reason from the model, which tried twice and then said it couldn't tell whether the order
existed. Google ADK stopped without an answer. The other three said there was no such order.

### How far to trust this

- One model, with two runs per standard question and one per stress question. Treat small differences in time, tokens or
  cost as chance.
- What each framework sends is not chance: it follows from the framework's defaults, for the versions listed in
  [requirements-diff.txt](requirements-diff.txt).
- Costs use the prices in `benchmark.py`. The price for saving to the cache is an estimate.
- Cached text expires. With long gaps between requests, caching saves less than it did here.
- With every framework at 100%, these questions can't show which framework gives better answers.

## Quick start

You need Python 3.12 or 3.13. CrewAI doesn't install on 3.14 yet.

```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-diff.txt
python request_diff.py --fake       # then open http://127.0.0.1:8002
```

`--fake` starts in dry-run mode, with scripted replies. It is free and needs no API key.

**On an Intel Mac**, `pip` fails on `lancedb`. Use this instead of the `pip` line:

```bash
pip install uv
uv pip install --python .venv/bin/python --only-binary :all: --override overrides-macos-intel.txt -r requirements.txt -r requirements-diff.txt
```

### Run it for real

```bash
python request_diff.py
```

Enter your Anthropic API key on the page. It is checked with a free request, stays in memory, and is forgotten when the
server stops. You can also set `ANTHROPIC_API_KEY` before you start the server.

Untick "Dry run", pick a Claude model, a question set and 1 to 5 runs per question. The 30 standard questions across all
six frameworks cost about $0.14 with Claude Haiku 5.5. Larger models cost more.

The proxy forwards your key to Anthropic but never saves it. Results are saved in `results/`, including the full text
of every request, and git ignores that folder.

The page shows:

- **Connected tools:** what each tool does, its inputs, and whether every framework really sent it to the model
- **Live view:** each step of a run while it happens, in all six frameworks on the same time scale
- **Latency by stage:** p50 and p95 for setup, model, extra API calls, tools and framework code
- **Cost per month:** an estimate for the number of runs you enter

To redraw the charts above from your own run:

```bash
python make_charts.py results/<file>.json
```

## Test your own tools

Put your tools (ordinary Python functions) and your questions in a folder, check them for free, then run them through
all six frameworks:

```bash
python check_pack.py packs/shop              # a small example to copy
python request_diff.py --pack packs/shop
```

See [docs/custom-tools.md](docs/custom-tools.md) for how to write one. Use test data: every question runs at least six
times.

## The simpler benchmark

`python benchmark.py` opens a second page at http://127.0.0.1:8001. It compares only the plain loop and LangGraph,
running both at the same moment on the same questions.

## Files

| File | What it does |
|---|---|
| `request_diff.py`, `static/diff.html`, `static/helpers.js` | The six-framework comparison: proxy, runners, analysis and page |
| `benchmark.py`, `static/index.html` | The two-agent benchmark. `request_diff.py` also uses its questions, checks and prices |
| `simple_agent.py` | The plain loop and the 6 tools |
| `langgraph_agent.py` | The same agent in LangGraph |
| `queries.json`, `stress_queries.json` | The 30 standard and 5 stress questions, with their answer checks |
| `fixtures/notes/` | The notes the agents read. Every run starts with a fresh copy |
| `tool_pack.py`, `check_pack.py`, `packs/` | Your own tools and questions, the free check, and an example |
| `make_charts.py`, `docs/` | The charts in this README, and the guide to custom tools |
| `tests/` | Run with `python -m unittest discover -s tests`. No API calls |

## Next

- A larger set of realistic business tools, to see how the added tokens grow with the number of tools
- MCP servers
- Multi-agent designs

## License

[MIT](LICENSE)
