# Framework Benchmark

**What does your agent framework add to every Claude request?**

The same agent, built five ways: a plain loop on the Anthropic SDK, LangGraph, CrewAI, Google ADK and Microsoft
Agent Framework. All five get the same model, system prompt, turn limit and tools. Everything else stays at each
framework's defaults.

Every request goes through a local proxy that records it, so you can see what each framework changed, where the
time went, and what the model was told when a tool failed. You run it on your own computer with your own API key.

## What we found

Claude Haiku 5.5, 23 December 2026.

1. **When tools work and answers are short, the framework doesn't change the answers.** Every framework found the
   right answer to all 30 multi-step questions.
2. **Defaults matter more than framework code.** Framework code took about 1% of run time or less. A low token limit and
   unhandled tool errors broke whole runs.
3. **Set `max_tokens` yourself, and catch errors inside your tools.** Those two steps avoid every stress test failure
   below.

### Time 

![Average time per run: CrewAI 9.48 seconds, the other four between 4.89 and 5.36 seconds](docs/time.svg)

CrewAI made about two extra `count_tokens` calls for each model call. They added 3.2 seconds per run, a third of its
total. The gaps between the other four come mostly from the model, which varies from run to run.

### What each framework sends

![Prompt tokens added to the first request: LangGraph 0, CrewAI 200, Google ADK 156, Microsoft Agent Framework 172](docs/tokens.svg)

The plain loop's first request averages 986 prompt tokens.

| Framework | `max_tokens` | What it changed | Cost per run |
|---|---|---|---|
| Plain loop | 16,000 (our choice) | – | $0.00075 |
| LangGraph | 16,000 (our choice) | Nothing | $0.00080 |
| CrewAI | 32,000 | Extends the system prompt, wraps the question in a task template, rewrites all 6 tool definitions, turns on prompt caching | $0.00049 |
| Google ADK | 8,192 | Adds a line to the system prompt, rewrites 4 tool definitions | $0.00086 |
| Microsoft Agent Framework | 1,024 | Rewrites all 6 tool definitions | $0.00085 |

The LangGraph agent calls the Anthropic SDK directly inside its nodes, so it sends exactly what we wrote. CrewAI is
the slowest and also the cheapest, because 85% of its prompt tokens were cached. The others would also get cheaper
with caching turned on.

### When things go wrong

Five stress questions: two that need long answers and three where a tool raises an exception. One run each.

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

### How far to trust this

- One model and one run per question. Treat small differences in time, tokens or cost as chance.
- What each framework sends is not chance: it follows from the framework's defaults, for the versions listed in
  [requirements-diff.txt](requirements-diff.txt).
- The automatic checks scored Microsoft Agent Framework 29/30, not 30/30. It found the right answer but saved it as
  `kgnotes` instead of `kg-notes`, because our tool description allowed only letters and digits. We have since fixed
  that question, and another with the same problem.
- With every framework at 30/30, these questions can't show which framework gives better answers.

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
export ANTHROPIC_API_KEY=...        # Windows cmd: set ANTHROPIC_API_KEY=...
python request_diff.py
```

Untick "Dry run", pick a Claude model, a question set and 1 to 5 runs per question. The 30 standard questions across all
five frameworks cost about $0.11 with Claude Haiku 5.5. Larger models cost more.

The proxy forwards your key to Anthropic but never saves it. Results are saved in `results/`, including the full text
of every request, and git ignores that folder.

To redraw the charts above from your own run:

```bash
python make_charts.py results/<file>.json
```

## Test your own tools

Put your tools (ordinary Python functions) and your questions in a folder, check them for free, then run them through
all five frameworks:

```bash
python check_pack.py packs/shop              # a small example to copy
python request_diff.py --pack packs/shop
```

See [docs/custom-tools.md](docs/custom-tools.md) for how to write one. Use test data: every question runs at least five
times.

## The simpler benchmark

`python benchmark.py` opens a second page at http://127.0.0.1:8001. It compares only the plain loop and LangGraph,
running both at the same moment on the same questions.

## Files

| File | What it does |
|---|---|
| `request_diff.py`, `static/diff.html` | The five-framework comparison: proxy, runners, analysis and page |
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
