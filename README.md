# Framework Benchmark

**We build the same AI agent six ways and record everything sent to Claude, to show what each framework adds, what it costs and what breaks.**

## Why this matters

An **AI agent** is a program that lets a model such as Claude use tools, like a calculator, until it can answer a question. An **agent framework** is a library that runs that loop for you.

Frameworks also change what is sent to the model. They can rewrite tool descriptions, add instructions and set limits. Most developers never see this, but it affects cost, speed and what happens when something fails.

We wanted to answer three questions:

1. What does each framework add to your requests?
2. What does that cost in money and time?
3. What happens when something goes wrong?

## What we built

1. **The same agent, six ways.** All six get the same model, system prompt (the standing instructions), tools and limit of 10 model calls. Everything else stays at each framework's defaults, because defaults are what most people use.
2. **A recording proxy.** A proxy is a program that sits between two others and passes messages along. Ours sits between the agents and Claude, forwards every request unchanged and keeps a copy. It never saves API keys.
3. **Two sets of questions.** 30 everyday questions that need several steps, and 5 stress questions designed to cause trouble. Answers are checked automatically.
4. **A local web page.** It starts the runs and compares each framework with a plain Python loop, our baseline.

## What we found

1. **On everyday questions, the framework didn't change the results.** All six got 30 out of 30.
2. **LangGraph showed no clear difference from the plain loop** in time or cost, with or without LangChain.
3. **CrewAI cost the least and took the longest.**
4. **Defaults broke runs.** A low output limit cut off long answers, and in two agents a single tool error ended the whole run.
5. **Framework code is fast.** It took about 1% of run time or less. Almost all the rest was waiting for the API.

### Everyday questions

Claude Haiku 5.5, 30 questions, one run each per framework (180 runs), 29 December 2026.

| Framework | Correct | Typical time (p50) | Slow runs (p95) | Input tokens | Cached input | Output tokens | Cost per 1,000 runs |
|---|---|---|---|---|---|---|---|
| Plain loop | 30/30 | 4.58 s | 6.81 s | 5,045 | 0% | 497 | $0.75 |
| LangGraph | 30/30 | 4.54 s | 6.79 s | 4,976 | 0% | 533 | $0.76 |
| LangGraph + LangChain | 30/30 | 4.41 s | 6.26 s | 5,129 | 0% | 510 | $0.77 |
| CrewAI | 30/30 | 9.34 s | 13.42 s | 5,890 | 85% | 620 | $0.47 |
| Google ADK | 30/30 | 4.78 s | 6.69 s | 5,725 | 0% | 489 | $0.82 |
| Microsoft Agent Framework | 30/30 | 5.46 s | 7.92 s | 5,748 | 0% | 500 | $0.82 |

- **p50:** half of the runs were faster than this. **p95:** 95% of the runs were faster than this.
- **Tokens** are the small pieces of text a model reads and writes, and what you pay for. The table shows averages per run.
- **Input tokens** are everything sent to Claude during a run. **Output tokens** are what Claude writes.
- **Cached input** is the share of input that was saved to or read from Claude's cache, a short-term store for repeated text.

![Average time per run: CrewAI 9.66 seconds, the other five between 4.49 and 5.80 seconds](docs/time.svg)

### Real difference or chance?

Claude's speed and answers vary from run to run, so small gaps can be luck. This table shows the average difference from the plain loop on the same questions.

| Framework | Time per run | Verdict | Cost per 1,000 runs | Verdict |
|---|---|---|---|---|
| LangGraph | +0.23 s (-0.02 to +0.49) | could be chance | +$0.01 (-$0.03 to +$0.06) | could be chance |
| LangGraph + LangChain | +0.12 s (-0.14 to +0.39) | could be chance | +$0.02 (-$0.03 to +$0.06) | could be chance |
| CrewAI | +5.17 s (+4.63 to +5.72) | clear | -$0.28 (-$0.33 to -$0.23) | clear |
| Google ADK | +0.22 s (0.00 to +0.43) | could be chance | +$0.06 (+$0.03 to +$0.10) | clear |
| Microsoft Agent Framework | +1.31 s (+1.01 to +1.59) | clear | +$0.07 (+$0.03 to +$0.12) | clear |

The brackets show a 95% range: our estimate of where the true average difference probably lies. It is not a guarantee. "Clear" means the whole range is on one side of zero.

<details>
<summary>How much can a time gap change between runs?</summary>

An earlier run that day covered five frameworks, without LangGraph + LangChain, with 2 runs per question. It gave the same verdicts, but Microsoft Agent Framework was only 0.49 s slower instead of 1.31 s. It was slower both times, but don't rely on the exact gap.

</details>

### What each framework changed

This compares each framework's first request with the plain loop's. **Prompt tokens** are the tokens in that request. A **tool definition** tells Claude a tool's name, purpose and inputs. `max_tokens` is the most Claude may write in one reply.

| Framework | Extra prompt tokens | `max_tokens` | What it changed |
|---|---|---|---|
| Plain loop | 0 (its first request averages 986) | 16,000 (our choice) | - |
| LangGraph | 0 | 16,000 (our choice) | Nothing |
| LangGraph + LangChain | 39 | 128,000 | Rewrites 4 tool definitions |
| CrewAI | 200 | 32,000 | Extends the system prompt, wraps the question in a template, rewrites all 6 tool definitions, turns on prompt caching |
| Google ADK | 156 | 8,192 | Adds a line to the system prompt, rewrites 4 tool definitions |
| Microsoft Agent Framework | 172 | 1,024 | Rewrites all 6 tool definitions |

![Prompt tokens added to the first request: LangGraph 0, LangGraph + LangChain 39, CrewAI 200, Google ADK 156, Microsoft Agent Framework 172](docs/tokens.svg)

### Why CrewAI is the cheapest but the slowest

**Cheapest:** an agent sends the same instructions again with every model call. **Prompt caching** lets Claude reuse that repeated text at a lower price, and CrewAI turns it on by default.

**Slowest:** CrewAI also sends extra requests that only count tokens. They cause about 3.3 of its 5.2 extra seconds per run.

<details>
<summary>The details: caching, token counting and Claude's thinking</summary>

**Caching**

- 82% of CrewAI's input was read from the cache, at a tenth of the normal price. Another 3% was being saved to it.
- Without caching, the same tokens would cost $0.90 per 1,000 runs, the most of the six.
- Our runs followed each other closely, so most of them reused text saved by an earlier run. Without that, the cost would be about $0.58, still the lowest of the six.

**Time**

- CrewAI makes about two `count_tokens` requests for each model call.
- Most of the remaining gap is longer waiting for Claude. We have not proved why.

**Claude's thinking**

- Claude can reason in "thinking blocks" before it uses a tool. Anthropic asks developers to send them back with the tool results.
- CrewAI sent back 0 of 63. The other five sent back all of theirs.
- This made no difference to these answers, but it might on harder tasks.

</details>

## Practical advice

With any framework:

1. **Set `max_tokens` yourself**, so long answers aren't cut off.
2. **Catch errors inside your tools**, so one failure doesn't end the run.
3. **Turn on prompt caching** if your agent sends the same instructions many times.

## How it works

```mermaid
flowchart TD
    Q[Question] --> A[Agent: one of six]
    A -->|request| P[Recording proxy: keeps a copy]
    P -->|same request, unchanged| C[Claude]
    C --> D{Does Claude want a tool?}
    D -->|Yes| T[Our Python code runs the tool]
    T -->|result| A
    D -->|No| F[Final answer]
```

A **model call** is one request to Claude for a reply. A **tool call** is one use of a tool. One question usually needs several of each.

### The six agents

The functions are in `request_diff.py`. An **SDK** is a library for calling a service, here Claude.

| Agent | Function | Parts used |
|---|---|---|
| Plain loop | `run_plain` | No framework: a Python `for` loop around the Anthropic SDK, in `simple_agent.py` |
| LangGraph | `run_langgraph` | `StateGraph`, in `langgraph_agent.py`. We write the steps, LangGraph runs them |
| LangGraph + LangChain | `run_langchain` | `create_agent` and `ChatAnthropic`. LangChain writes the steps |
| CrewAI | `run_crewai` | One `Agent` with one `Task`, run by a `Crew` |
| Google ADK | `run_adk` | `LlmAgent` with `AnthropicLlm`, run by `InMemoryRunner` |
| Microsoft Agent Framework | `run_agent_framework` | `Agent` with `AnthropicClient` |

### The six tools

Every agent gets the same six. Claude never runs a tool itself. It asks for one, and our Python code runs it.

| Tool | What it does |
|---|---|
| `calculator` | Works out a sum |
| `unit_convert` | Converts km/miles, kg/lb, C/F and litres/gallons |
| `get_time` | Gives the current date and time |
| `read_note` | Reads a saved note |
| `save_note` | Saves a note |
| `list_notes` | Lists the names of all notes |

## LangGraph with and without LangChain

**LangGraph** runs an agent as a graph. **Nodes** do the work, **edges** decide what runs next, and a shared **state** holds the conversation.

**LangChain** is a toolkit of ready-made parts. Its `create_agent` builds a LangGraph graph for you.

So both of these agents run on LangGraph. We did not test LangChain without LangGraph.

| | Without LangChain | With LangChain |
|---|---|---|
| Who writes the steps | We do | LangChain does |
| Who calls Claude | Our code, with the Anthropic SDK | `ChatAnthropic` |
| Tool definitions sent | Exactly as we wrote them | 4 of the 6 are rewritten |
| `max_tokens` | 16,000 (our choice) | 128,000 (its default) |
| When a tool raises an error | Our code sends Claude the error | The run stops, unless you add error handling such as `ToolErrorMiddleware` |

<details>
<summary>Without LangChain: what each part does</summary>

We wrote every part in `langgraph_agent.py`.

| Part | What it does |
|---|---|
| `AgentState` | The shared state: messages, number of model calls, why Claude stopped, and the answer |
| `agent_node` | Sends the conversation to Claude once and saves the reply |
| `route_after_agent` | Goes to the tools if Claude asked for one and is under the 10-call limit, otherwise ends |
| `tools_node` | Runs every tool Claude asked for and adds the results to the messages |
| `run_tool` | Finds the right Python function and runs it. If it fails, Claude gets the error message |
| `builder.compile()` | Joins the parts into a graph that can run |
| `run_agent` | Starts the graph with a question and returns the answer |

</details>

<details>
<summary>With LangChain: what each part does</summary>

This takes about three lines, in `run_langchain` in `request_diff.py`.

| Part | What it does |
|---|---|
| `ChatAnthropic` | LangChain's wrapper for calling Claude |
| `create_agent` | Builds the graph, with a `model` node and a `tools` node |
| `agent.invoke` | Starts the graph with a question. The last message is the answer |

</details>

### One question, step by step

*"Read my note called trip. What is the total distance of the whole trip in km?"*

| Model call | What Claude does | Result |
|---|---|---|
| 1 | Asks for `read_note` with `trip` | Day 1 is 310 km, day 2 is 185 miles, day 3 is 240 km |
| 2 | Asks for `unit_convert` for 185 miles | 297.7 km |
| 3 | Asks for `calculator` with `310 + 297.7 + 240` | 847.7 |
| 4 | Answers | About 847.7 km |

That is 4 model calls and 3 tool calls. The plain loop and both LangGraph agents took the same steps. LangGraph without LangChain took 3.6 seconds, almost all of it waiting for Claude.

## What happens when things go wrong

We asked 5 stress questions, one run each, on 29 December 2026. Two need long answers. In the other three, a tool raises an error.

| Framework | Correct | What happened |
|---|---|---|
| Plain loop | 5/5 | Our own code catches tool errors |
| LangGraph | 5/5 | Our own code catches tool errors |
| CrewAI | 5/5 | Claude sees the error message, but it isn't marked as an error |
| Microsoft Agent Framework | 3/5 | Both long answers were cut off at 1,024 tokens. For tool errors, Claude sees only "Function failed" |
| LangGraph + LangChain | 2/5 | A tool error ends the whole run |
| Google ADK | 1/5 | A tool error ends the whole run. One crash was unplanned: Claude typed `^` into the calculator |

- **Output limits:** when a reply reaches `max_tokens`, Claude stops writing, even in the middle of a sentence.
- **Tool errors:** if Claude sees the error message, it can try something else or explain the problem. If the run stops, the user gets no answer.

These are defaults, and you can change them. Two earlier runs, before LangGraph + LangChain was added, showed the same pattern.

<details>
<summary>Example: a shop order that doesn't exist</summary>

In the [example shop](packs/shop), we asked about an order that doesn't exist.

- **Plain loop, LangGraph and CrewAI** said there was no such order.
- **Microsoft Agent Framework** hid the reason from Claude, which tried twice and then said it couldn't tell whether the order existed.
- **Google ADK** stopped without an answer.

LangGraph + LangChain was added later, so it has no result here.

</details>

## Try it yourself

You need Python 3.12 or 3.13. CrewAI doesn't install on 3.14 yet.

### Install and do a free dry run

First download the code from [the repository](https://github.com/AIProjectsYuvraj/framework-benchmark) and open its folder in a terminal.

```bash
python3.12 -m venv .venv            # Windows: py -3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-diff.txt
python request_diff.py --fake       # then open http://127.0.0.1:8002
```

`--fake` is a dry run with scripted replies. It is free and needs no API key, the private code that lets a program use your Claude account.

<details>
<summary>On an Intel Mac</summary>

`pip` fails on `lancedb`. Use this instead of the `pip` line:

```bash
pip install uv
uv pip install --python .venv/bin/python --only-binary :all: --override overrides-macos-intel.txt -r requirements.txt -r requirements-diff.txt
```

</details>

### Run it for real

```bash
python request_diff.py
```

1. Enter your Anthropic API key on the page, or set `ANTHROPIC_API_KEY` first. A key entered on the page stays in memory only.
2. Untick "Dry run", then choose a model and questions.
3. Start the run. The 30 questions across all six frameworks cost about $0.14 with Claude Haiku 5.5.

A run stops at the spending limit, $1 unless you change it. The limit is checked between runs, so the last run can go slightly over. Results are saved in `results/`, which git ignores. They include the full text of every request.

<details>
<summary>What the page shows</summary>

- **Live view:** each step of a run while it happens
- **Connected tools:** what each tool does, and whether every framework sent it to Claude
- **Results:** correct answers, time, tokens and cost
- **Time per stage:** setup, model, extra API calls, tools and framework code
- **Real gap or chance:** the difference from the plain loop, with its range
- **Claude's thinking:** whether each framework sends it back
- **Loading time:** how long each framework takes to load
- **Monthly cost:** an estimate for the number of runs you enter
- **Stop button and spending limit**

</details>

### Test your own tools

Put your tools (ordinary Python functions) and questions in a folder. Check them for free, then run them:

```bash
python check_pack.py packs/shop              # a small example to copy
python request_diff.py --pack packs/shop
```

Use test data, because every question runs at least six times. The [custom tools guide](docs/custom-tools.md) explains how to write your own.

### Run the simpler benchmark

This page compares only the plain loop and LangGraph. Open http://127.0.0.1:8001 after you start it.

```bash
python benchmark.py
```

### Redraw the charts from your own run

```bash
python make_charts.py results/<file>.json
```

## Limits of this test

- We tested one model, with one run per question.
- The questions are short and ran one at a time. Long conversations and many users at once are not tested.
- Claude's speed changes during the day, so the size of a time gap can change.
- All six got 30/30, so this can't show which framework gives better answers.
- CrewAI requires a role and a goal. We wrote short ones, so some of its 200 extra tokens are our wording.
- Results apply to the versions in [requirements-diff.txt](requirements-diff.txt). Costs use list prices.

## Project files

| File | What it does |
|---|---|
| `request_diff.py`, `static/diff.html`, `static/helpers.js` | The six-framework comparison and its page |
| `benchmark.py`, `static/index.html` | The simpler two-agent page |
| `simple_agent.py` | The plain loop and the six tools |
| `langgraph_agent.py` | The same agent in LangGraph |
| `queries.json`, `stress_queries.json` | The 30 everyday and 5 stress questions |
| `fixtures/notes/` | The notes the agents read |
| `tool_pack.py`, `check_pack.py`, `packs/` | Testing your own tools |
| `make_charts.py`, `docs/` | The charts and the custom tools guide |
| `tests/` | Automatic tests that make no API calls |

Run the tests with:

```bash
python -m unittest discover -s tests
```

## What's next

- A larger set of realistic business tools
- MCP servers (MCP is a standard way to connect tools to AI models)
- Multi-agent designs, where several agents share a task

## License

[MIT](LICENSE)
