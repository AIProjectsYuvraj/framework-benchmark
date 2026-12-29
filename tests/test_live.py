"""Tests for the API key box, the tools panel, the run flow, the stage table and the monthly estimate.

No Claude calls: "real" runs here go to a small stand-in for the Anthropic API on this computer.

    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from unittest import mock

import uvicorn
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import langgraph_agent
import request_diff
import simple_agent
import tool_pack

GOOD_KEY = "sk-ant-test-good-0123456789"
BAD_KEY = "sk-ant-test-bad-0123456789"
MODEL = "claude-haiku-5-5"
FRAMEWORKS = list(request_diff.FRAMEWORKS)


class StandIn(BaseHTTPRequestHandler):
    """Answers like the Anthropic API, using the dry run's scripted replies. Remembers the keys it was sent."""

    keys: ClassVar[list[str]] = []

    def _reply(self, status, data, kind="application/json"):
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _key(self):
        return self.headers.get("x-api-key") or (self.headers.get("authorization") or "").removeprefix("Bearer ")

    def do_GET(self):
        ok = self._key() == GOOD_KEY
        self._reply(200 if ok else 401, b'{"data": []}' if ok else b'{"error": {"message": "invalid x-api-key"}}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        StandIn.keys.append(self._key())
        if self._key() != GOOD_KEY:
            # A careless server that repeats the key back in its error message.
            self._reply(401, json.dumps({"type": "error", "error": {"type": "authentication_error", "message": f"bad key {self._key()}"}}).encode())
        elif self.path.split("?")[0].endswith("count_tokens"):
            self._reply(200, b'{"input_tokens": 10}')
        elif body.get("stream"):
            self._reply(200, request_diff._fake_sse(request_diff._fake_message(body)), "text/event-stream")
        else:
            self._reply(200, json.dumps(request_diff._fake_message(body)).encode())

    def log_message(self, *args):
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerCase(unittest.TestCase):
    """The app with no key anywhere, talking to the stand-in API, saving results in a temporary folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Path(folder.name) / "results"
        api = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        threading.Thread(target=api.serve_forever, daemon=True).start()
        self.addCleanup(api.server_close)
        self.addCleanup(api.shutdown)
        StandIn.keys = []
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        for patch in (mock.patch.dict(os.environ, env, clear=True), mock.patch.object(request_diff, "RESULTS_DIR", self.results),
                      mock.patch.object(request_diff, "UPSTREAM", f"http://127.0.0.1:{api.server_port}"),
                      mock.patch.object(request_diff, "PAGE_KEY", None), mock.patch.object(request_diff, "_http", None),
                      mock.patch.object(request_diff, "_signed_in", return_value=False),
                      mock.patch.object(request_diff, "startup_times", return_value={}),
                      mock.patch.dict(request_diff.EXPERIMENTS, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.web = TestClient(request_diff.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    def serve(self):
        """Really listen on a port, so the frameworks can reach the proxy."""
        port = free_port()
        patch = mock.patch.object(request_diff, "PORT", port)
        patch.start()
        self.addCleanup(patch.stop)
        server = uvicorn.Server(uvicorn.Config(request_diff.app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(setattr, server, "should_exit", True)
        while not server.started:
            time.sleep(0.02)


class KeyTests(ServerCase):
    def status(self):
        return self.web.get("/api/config").json()["key"]

    def test_missing_then_entered_then_removed(self):
        self.assertEqual(self.status(), "missing")
        reply = self.web.post("/api/key", json={"key": f"  {GOOD_KEY}\n"})
        self.assertEqual((reply.status_code, reply.json()), (200, {"key": "page", "checked": True}))
        self.assertNotIn(GOOD_KEY, self.web.get("/api/config").text)
        self.assertEqual(self.web.delete("/api/key").json(), {"key": "missing"})

    def test_key_from_the_terminal_is_recognised_and_the_page_key_wins(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-from-terminal"}):
            self.assertEqual(self.status(), "environment")
            self.web.post("/api/key", json={"key": GOOD_KEY})
            self.assertEqual(self.status(), "page")

    def test_wrong_keys_are_refused_and_not_repeated_back(self):
        for key in (BAD_KEY, "hello", "", "sk-ant-two words", "sk-ant-é"):
            with self.subTest(key):
                reply = self.web.post("/api/key", json={"key": key})
                self.assertEqual(reply.status_code, 400)
                if key:
                    self.assertNotIn(key, reply.text)
        self.assertEqual(self.status(), "missing")

    def test_key_is_kept_when_anthropic_cannot_be_reached(self):
        with mock.patch.object(request_diff, "UPSTREAM", f"http://127.0.0.1:{free_port()}"):
            self.assertEqual(self.web.post("/api/key", json={"key": GOOD_KEY}).json(), {"key": "page", "checked": False})

    def test_key_is_only_accepted_on_this_computer(self):
        elsewhere = TestClient(request_diff.app, base_url="http://192.168.1.20:8002")
        self.assertEqual(elsewhere.post("/api/key", json={"key": GOOD_KEY}).status_code, 403)
        self.assertEqual(self.status(), "missing")

    def test_real_run_without_a_key_is_refused_but_a_dry_run_is_not(self):
        reply = self.web.post("/api/diff", json={"model": MODEL, "fake": False})
        self.assertEqual(reply.status_code, 400)
        self.assertIn("API key", reply.json()["detail"])
        with mock.patch.object(request_diff.DiffExperiment, "run"):
            self.assertEqual(self.web.post("/api/diff", json={"model": MODEL, "fake": True}).status_code, 200)

    def test_every_framework_uses_the_page_key_and_nothing_saves_it(self):
        self.serve()
        question = request_diff.QUERIES[0]
        with mock.patch.dict(request_diff.SUITES, {"standard": [question]}), contextlib.redirect_stdout(io.StringIO()):
            for key, works in ((GOOD_KEY, True), (BAD_KEY, False)):
                with self.subTest(works=works):
                    StandIn.keys = []
                    exp = request_diff.DiffExperiment(MODEL, False, api_key=key)
                    exp.run()
                    self.assertEqual([r["framework"] for r in exp.runs], FRAMEWORKS)
                    self.assertEqual({r["framework"] for r in exp.runs if r["correct"]}, set(FRAMEWORKS) if works else set())
                    self.assertEqual(set(StandIn.keys), {key})
                    self.assertNotIn(key, (self.results / f"{exp.id}.json").read_text(encoding="utf-8"))
                    self.assertNotIn(key, json.dumps(exp.meta(), default=str))


class ToolPanelTests(ServerCase):
    def test_tools_are_described_with_their_inputs(self):
        tools = self.web.get("/api/config").json()["tool_sets"]["standard"]
        self.assertEqual([t["name"] for t in tools], [t["name"] for t in simple_agent.TOOLS])
        convert = next(t for t in tools if t["name"] == "unit_convert")
        self.assertEqual(convert["inputs"][0], {"name": "value", "type": "number", "required": True, "description": "The value to convert"})
        self.assertEqual(next(t for t in tools if t["name"] == "get_time")["inputs"], [])

    def test_optional_and_mixed_inputs(self):
        [tool] = request_diff.tool_list([{"name": "find", "input_schema": {"type": "object", "required": ["a"], "properties": {
            "a": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "b": {"enum": ["x", "y"]}, "c": {}}}}])
        self.assertEqual([(i["type"], i["required"]) for i in tool["inputs"]], [("string or null", True), ("x or y", False), ("any", False)])
        self.assertEqual(tool["description"], "")

    def test_saved_results_show_the_tools_they_were_run_with(self):
        pack = tool_pack.load_pack(ROOT / "packs" / "shop")
        body = {"messages": [{"role": "user", "content": "hi"}], "tools": pack.definitions}
        call = {"type": "tool_call", "name": "get_order", "args": {}, "output": "", "raised": False}
        run = {"query_id": 201, "answer": "", "error": None, "correct": True, "checks": [], "wall_ms": 1, "tools_used": [], "model": MODEL,
               "requests": [{"method": "POST", "path": "/v1/messages", "body": body}],
               "trace": [{**call, "is_error": False, "duration_ms": 2}, {**call, "is_error": True, "duration_ms": 4}]}
        less = {**run, "framework": "adk", "requests": [{**run["requests"][0], "body": {**body, "tools": pack.definitions[:1]}}]}
        saved = {"id": "diff_x", "suite": "custom", "queries": pack.questions, "status": "finished", "runs": [{**run, "framework": "plain"}, less]}
        self.results.mkdir()
        (self.results / "diff_x.json").write_text(json.dumps(saved), encoding="utf-8")
        data = self.web.get("/api/diff/diff_x").json()
        self.assertEqual([t["name"] for t in data["tools"]], ["get_order", "find_orders", "refund_order"])
        usage = data["analysis"]["tool_usage"]
        self.assertEqual(usage["get_order"], {"calls": 4, "errors": 2, "p50_ms": 3, "sent_by": ["plain", "adk"]})
        self.assertEqual(usage["find_orders"], {"calls": 0, "errors": 0, "p50_ms": None, "sent_by": ["plain"]})


def request(t0, t1, path="/v1/messages", **extra):
    return {"method": "POST", "path": path, "t0": t0, "t1": t1, "latency_ms": None if t1 is None else (t1 - t0) * 1000, "body": {}, **extra}


def timed_run(**changes):
    """100 ms setup, 50 ms token count, 850 ms model, 20 ms tool with 10 ms of framework code around it, 500 ms model, 70 ms to finish."""
    return {"framework": "crewai", "query_id": 1, "repeat": 1, "model": MODEL, "answer": "x", "error": None, "correct": True, "checks": [],
            "started": 1000.0, "ended": 1001.6, "wall_ms": 1600, "tools_used": ["calculator"],
            "requests": [request(1000.1, 1000.15, "/v1/messages/count_tokens"), request(1000.15, 1001.0, tool_requests=["calculator"]),
                         request(1001.03, 1001.53)],
            "trace": [{"type": "tool_call", "name": "calculator", "args": {}, "is_error": False, "output": "1", "t0": 1001.005, "duration_ms": 20}], **changes}


class StageTests(unittest.TestCase):
    def test_finished_run_is_split_into_steps_without_gaps(self):
        steps = request_diff.stages(timed_run())
        self.assertEqual([(s["kind"], round(s["ms"])) for s in steps],
                         [("setup", 100), ("other_api", 50), ("model", 850), ("framework", 5), ("tool", 20), ("framework", 5), ("model", 500), ("framework", 70)])
        self.assertAlmostEqual(sum(s["ms"] for s in steps), 1600, places=0)
        self.assertEqual(steps[4]["label"], "calculator")
        self.assertFalse(any(s["running"] for s in steps))

    def test_running_model_call_and_running_tool(self):
        waiting = timed_run(ended=None, requests=[request(1000.1, None)], trace=[])
        last = request_diff.stages(waiting, now=1002.1)[-1]
        self.assertEqual((last["kind"], round(last["ms"]), last["running"]), ("model", 2000, True))
        in_tool = timed_run(ended=None, requests=[request(1000.1, 1000.5, tool_requests=["calculator"])], trace=[])
        last = request_diff.stages(in_tool, now=1000.8)[-1]
        self.assertEqual((last["kind"], last["label"], round(last["ms"]), last["running"]), ("tool", "calculator", 300, True))

    def test_run_that_has_not_sent_anything_or_has_no_timestamps(self):
        self.assertEqual([(s["kind"], s["running"]) for s in request_diff.stages(timed_run(ended=None, requests=[], trace=[]), now=1000.4)], [("setup", True)])
        self.assertEqual(request_diff.stages(timed_run(started=None)), [])

    def test_tools_that_ran_at_the_same_time_are_not_counted_as_gaps(self):
        tool = timed_run()["trace"][0]
        steps = request_diff.stages(timed_run(trace=[tool, {**tool, "name": "get_time"}]))
        self.assertEqual([s["label"] for s in steps if s["kind"] == "tool"], ["calculator", "get_time"])
        self.assertEqual(sum(s["kind"] == "framework" for s in steps), 3)

    def test_older_results_without_tool_start_times(self):
        """The plain loop used to save only the turn: its tools ran right after that turn's model call."""
        tool = {k: v for k, v in timed_run()["trace"][0].items() if k != "t0"}
        run = timed_run(requests=[request(1000.1, 1000.5), request(1000.6, 1001.6)], trace=[{**tool, "turn": 1}, {**tool, "turn": 1, "name": "get_time"}])
        self.assertEqual([(s["label"], round(s["start_ms"]), round(s["ms"])) for s in request_diff.stages(run) if s["kind"] == "tool"],
                         [("calculator", 500, 20), ("get_time", 520, 20)])
        self.assertEqual([s for s in request_diff.stages(timed_run(trace=[tool])) if s["kind"] == "tool"], [])

    def test_plain_agents_record_when_each_tool_started(self):
        question = next(q for q in request_diff.QUERIES if request_diff.FAKE_SCRIPTS[q["id"]][0])
        client = mock.Mock()
        for agent in (simple_agent, langgraph_agent):
            with self.subTest(agent.__name__), contextlib.redirect_stdout(io.StringIO()):
                tool = mock.Mock(type="tool_use", id="t", input={})
                tool.name = "get_time"
                usage = mock.Mock(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None)
                client.beta.messages.create.side_effect = [mock.Mock(content=[tool], stop_reason="tool_use", usage=usage),
                                                           mock.Mock(content=[mock.Mock(type="text", text="done")], stop_reason="end_turn", usage=usage)]
                trace, before = [], time.time()
                agent.run_agent(question["text"], model=MODEL, client=client, trace=trace)
                [call] = [t for t in trace if t["type"] == "tool_call"]
                self.assertTrue(before <= call["t0"] <= time.time())

    def test_latency_table_has_p50_p95_and_share_for_every_stage(self):
        runs = [timed_run(repeat=i) for i in range(21)]
        stats = request_diff.analyze(runs)["metrics"]["crewai"]["stages"]
        self.assertEqual({k: v["p50"] for k, v in stats.items()},
                         {"setup": 100, "model": 1350, "other_api": 50, "tool": 20, "framework": 80, "total": 1600})
        self.assertEqual(stats["model"]["p95"], 1350)
        self.assertAlmostEqual(stats["model"]["share"], 84.4)
        self.assertEqual(stats["total"]["share"], 100)
        few = request_diff.analyze(runs[:5])["metrics"]["crewai"]["stages"]
        self.assertIsNone(few["model"]["p95"])
        self.assertIsNone(request_diff.analyze(runs[:5])["metrics"]["adk"]["stages"])


class FlowTests(ServerCase):
    def test_flow_follows_the_current_question(self):
        exp = request_diff.DiffExperiment(MODEL, True)
        request_diff.EXPERIMENTS[exp.id] = exp
        exp.runs = [timed_run(framework="plain"), timed_run(framework="langgraph", correct=False)]
        exp.live = {**timed_run(framework="langchain"), "started": time.time() - 1, "ended": None, "requests": [], "trace": []}
        flow = self.web.get(f"/api/diff/{exp.id}/flow").json()
        self.assertEqual((flow["query_id"], flow["repeat"], flow["live"], flow["text"]), (1, 1, True, request_diff.QUERIES[0]["text"]))
        self.assertEqual([(lane["framework"], lane["status"]) for lane in flow["lanes"]],
                         list(zip(FRAMEWORKS, ["correct", "wrong", "running", "waiting", "waiting", "waiting"])))
        self.assertGreaterEqual(flow["lanes"][2]["ms"], 1000)
        self.assertEqual(flow["lanes"][2]["stages"][0]["kind"], "setup")

    def test_flow_of_a_chosen_finished_question(self):
        exp = request_diff.DiffExperiment(MODEL, True)
        exp.runs, exp.status = [timed_run(), timed_run(framework="adk", query_id=2, correct=False, error="boom")], "finished"
        request_diff.EXPERIMENTS[exp.id] = exp
        lanes = {lane["framework"]: lane for lane in self.web.get(f"/api/diff/{exp.id}/flow?query_id=2").json()["lanes"]}
        self.assertEqual((lanes["adk"]["status"], lanes["crewai"]["status"]), ("crashed", "not run"))
        self.assertEqual(self.web.get(f"/api/diff/{exp.id}/flow?query_id=999").status_code, 404)
        self.assertEqual(self.web.get("/api/diff/diff_nope/flow").status_code, 404)


class LangChainTests(ServerCase):
    def test_uses_langchains_defaults(self):
        """The point of this agent: LangChain's own model wrapper and error handling, not ours."""
        self.serve()
        with contextlib.redirect_stdout(io.StringIO()):
            ok = request_diff.run_one("langchain", request_diff.QUERIES[0], MODEL, fake=True)
            crash = request_diff.run_one("langchain", next(q for q in request_diff.STRESS_QUERIES if q["id"] == 103), MODEL, fake=True)
        self.assertTrue(ok["correct"], ok["error"] or ok["checks"])
        first = request_diff._first_request(ok)
        self.assertIn("langchain", first["headers"]["user-agent"].lower())
        self.assertEqual(len(first["body"]["tools"]), len(simple_agent.TOOLS))
        self.assertEqual(request_diff.failure(crash)["kind"], "tool")


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class PageLogicTests(unittest.TestCase):
    def js(self, expression):
        code = f"const h = require({json.dumps(str(ROOT / 'static' / 'helpers.js'))}); console.log(JSON.stringify({expression}))"
        return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)

    def test_monthly_estimate(self):
        metrics = {"plain": {"avg_wall_ms": 3600, "cost_per_1k": {"total": 0.8}}, "crewai": {"avg_wall_ms": 7200, "cost_per_1k": {"total": 0.5}},
                   "adk": {"avg_wall_ms": None, "cost_per_1k": None}}
        got = self.js(f"h.monthly({json.dumps(metrics)}, 1000000)")
        self.assertEqual(got["plain"], {"cost": 800, "costDiff": 0, "hours": 1000, "hoursDiff": 0})
        self.assertEqual(got["crewai"], {"cost": 500, "costDiff": -300, "hours": 2000, "hoursDiff": 1000})
        self.assertEqual(got["adk"], {"cost": None, "costDiff": None, "hours": None, "hoursDiff": None})

    def test_failed_runs_per_month(self):
        got = self.js("h.failedRuns({plain: {success_rate: 100}, adk: {success_rate: 20}, crewai: {success_rate: null}}, 1000)")
        self.assertEqual(got, {"plain": 0, "adk": 800, "crewai": None})

    def test_what_a_framework_does_when_a_tool_fails(self):
        got = self.js("""[{count: 3, stopped: 3, message_passed: 0, flagged: 0}, {count: 3, stopped: 0, message_passed: 0, flagged: 3},
            {count: 2, message_passed: 2, flagged: 0}, {count: 4, stopped: 1, message_passed: 2, flagged: 0}].map(h.toolFailure)""")
        self.assertEqual(got, ["stops the whole run", "hides the error message, flags it as an error (is_error) 3/3",
                               "passes the error message on, does not flag it as an error",
                               "stops the whole run 1 of 4 times, passes the message on 2 of 3 times, does not flag it as an error"])

    def test_run_counts_typed_by_people(self):
        self.assertEqual(self.js('["100,000", " 5000 ", "0", "-3", "abc", "", "1.5", "99999999999999"].map(h.parseRuns)'),
                         [100000, 5000, None, None, None, None, None, None])

    def test_steps_are_grouped_and_tiny_gaps_left_out(self):
        step = [{"kind": "setup", "label": "Setup", "ms": 2, "running": False}, {"kind": "other_api", "label": "count_tokens", "ms": 300, "running": False},
                {"kind": "framework", "label": "Framework code", "ms": 1, "running": False}, {"kind": "other_api", "label": "count_tokens", "ms": 200, "running": False},
                {"kind": "model", "label": "Model", "ms": 900, "running": True}]
        got = self.js(f"h.groupSteps({json.dumps(step)})")
        self.assertEqual([(s["label"], s["ms"], s["count"], s["running"]) for s in got],
                         [("Setup", 2, 1, False), ("count_tokens", 500, 2, False), ("Model", 900, 1, True)])


if __name__ == "__main__":
    unittest.main()
