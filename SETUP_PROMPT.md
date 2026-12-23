I have a small Python project called "agent-benchmark": a plain Claude tool-use agent (simple_agent.py), the same agent built with LangGraph (langgraph_agent.py), a FastAPI server with a web page that benchmarks the two side by side (benchmark.py, static/index.html, queries.json, fixtures/notes/), and a "request diff" tool that runs the same agent in five frameworks through a recording proxy (request_diff.py, static/diff.html, stress_queries.json, requirements-diff.txt). Set it up on this computer.

## 1. Get the files

- If this folder already contains simple_agent.py, langgraph_agent.py, benchmark.py, queries.json, requirements.txt, request_diff.py, stress_queries.json, requirements-diff.txt, static/index.html, static/diff.html and fixtures/notes/ (I unzipped them here), use those.
- Otherwise, if you have the claude-artifacts tools, fetch them from the artifact with slug 539548a6-5ee2-4305-a269-8df98868b2dd: call list_files, then read_file with `paths` for every file whose path starts with `project/`, and write each one into this folder with the `project/` prefix removed, keeping the subfolders. Skip the artifact's own index.html (that is only the download page).
- If neither works, stop and tell me.

## 2. Set up

1. Detect my OS and use the right commands (Windows cmd/PowerShell vs macOS/Linux).
2. Check that Python 3.12 or 3.13 is installed (CrewAI, used by the request diff, does not install on 3.14 yet). If only 3.14 is available, tell me before going on.
3. Create a virtual environment in `.venv` with that Python and install both `requirements.txt` and `requirements-diff.txt` into it.
4. Create a `.gitignore` containing: `.venv/`, `__pycache__/`, `*.pyc`, `results/`, `.env`, `.env.*`.

## 3. Verify it works without spending money

Do not make any real Claude API calls, and do not ask me to paste an API key into the chat.

1. Start `python benchmark.py --fake --port 8001` in the background.
2. GET `http://127.0.0.1:8001/api/config` and check that `fairness.tools_identical`, `fairness.prompt_identical` and `fairness.max_turns_identical` are all true.
3. POST `http://127.0.0.1:8001/api/experiments` with JSON `{"model": "claude-haiku-5-5", "repeats": 1, "fake": true}`. It returns an `id`.
4. Poll GET `/api/experiments/{id}` until `status` is `finished` (20 runs). Check that no run has an `error`.
5. Stop the server.
6. Start `python request_diff.py --fake --port 8002` in the background. POST `http://127.0.0.1:8002/api/diff` with JSON `{"model": "claude-haiku-5-5", "fake": true, "suite": "stress", "repeats": 1}`, then poll GET `/api/diff/{id}` until `status` is `finished` (25 runs). Expected in a dry run: Google ADK crashes on Q103-Q105 (a tool raising an exception ends its run) and Microsoft Agent Framework is cut off on Q101-Q102. Those are the findings, not setup errors; any other `error` is a problem.
7. Stop the server, then delete the `results/` folder these tests created.
8. Report what passed. If anything failed, fix it and explain what you changed.

## 4. Finish

1. Initialise a git repository and make a first commit (do not push anywhere).
2. Tell me how to run it for real: sign in with `ant auth login` or set `ANTHROPIC_API_KEY` in the terminal myself, then `python benchmark.py` and open http://127.0.0.1:8001. Untick "Dry run", start with Claude Haiku 5.5 and 1 run per query. For the request diff: `python request_diff.py` and open http://127.0.0.1:8002 (CrewAI needs `ANTHROPIC_API_KEY` set in that terminal; `ant auth login` alone is not enough for it).

## Context for later (do not start these until I ask)

- Replace the 10 easy queries with about 30 harder ones that cross tool domains, because both agents currently score 100%.
- Add two multi-agent designs (router + specialists, and supervisor + workers) with the same model and tools, and make the page compare 4 agents instead of 2.
- Add confidence intervals and paired significance tests to the summary, and write a portfolio README with results charts.
