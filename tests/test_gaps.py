"""Tests for fair comparisons and safe paid runs. No Claude calls.

    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from test_live import FRAMEWORKS, MODEL, ServerCase, StandIn, timed_run
from test_metrics import metrics, run

import benchmark
import request_diff

LOCAL = ("127.0.0.1", 50000)


def finished(fw, query, correct=True, cost_tokens=1000):
    """A quick stand-in for run_one."""
    return {**run(100, new=cost_tokens, framework=fw), "query_id": query["id"], "correct": correct}


class FairComparisonTests(ServerCase):
    def test_every_framework_gets_every_position_equally_often(self):
        exp = request_diff.DiffExperiment(MODEL, True, repeats=2)
        with mock.patch.object(request_diff, "run_one", side_effect=lambda fw, q, *a, **k: finished(fw, q)):
            exp.run()
        size = len(FRAMEWORKS)
        rounds = [[r["framework"] for r in exp.runs[i:i + size]] for i in range(0, len(exp.runs), size)]
        self.assertTrue(all(sorted(r) == sorted(FRAMEWORKS) for r in rounds))
        for fw in FRAMEWORKS:
            self.assertEqual({p: sum(r[p] == fw for r in rounds) for p in range(size)}, dict.fromkeys(range(size), len(rounds) // size))

    def test_only_framework_defaults_differ_on_opus(self):
        """Our own agents must not ask for a fallback model that the frameworks don't ask for."""
        self.serve()
        with contextlib.redirect_stdout(io.StringIO()):
            for fw in ("plain", "langgraph"):
                first = request_diff._first_request(request_diff.run_one(fw, request_diff.QUERIES[0], "claude-opus-5-5", fake=True))
                self.assertNotIn("fallbacks", first["body"])
                self.assertNotIn("anthropic-beta", first["headers"])

    def test_dry_run_shows_which_frameworks_drop_claudes_thinking(self):
        self.serve()
        found = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for fw in FRAMEWORKS:
                found[fw] = request_diff.derive(request_diff.run_one(fw, request_diff.QUERIES[0], MODEL, fake=True))
        self.assertEqual({d["thinking_received"] for d in found.values()}, {3})
        self.assertEqual((found["plain"]["thinking_sent_back"], found["crewai"]["thinking_sent_back"]), (3, 0))

    def test_thinking_is_counted_in_json_and_streamed_replies(self):
        message = {"model": "m", "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1},
                   "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "tool_use", "id": "t", "name": "x", "input": {}}]}
        self.assertEqual(request_diff._parse_response(json.dumps(message).encode(), "application/json", 200)["thinking_blocks"], 1)
        self.assertEqual(request_diff._parse_response(request_diff._fake_sse(message), "text/event-stream", 200)["thinking_blocks"], 1)

    def test_older_results_do_not_claim_to_know_what_was_received(self):
        self.assertIsNone(request_diff.derive(timed_run())["thinking_received"])

    def test_dry_runs_do_not_wait_for_the_start_up_measurement(self):
        with mock.patch.object(request_diff, "startup_times", return_value={"plain": 1.0}) as measure:
            for fake, calls in ((True, 0), (False, 1)):
                exp = request_diff.DiffExperiment(MODEL, fake, "stress", 1, "sk-ant-test")
                exp.stop_asked = True  # ends before the first question, so nothing is sent
                exp.run()
                self.assertEqual((measure.call_count, bool(exp.startup_ms)), (calls, not fake))

    def test_start_up_is_measured_in_a_fresh_process(self):
        self.assertGreater(request_diff._startup_ms("plain"), 1)
        with mock.patch.dict(request_diff.STARTUP, {"plain": "import does_not_exist"}):
            self.assertIsNone(request_diff._startup_ms("plain"))
        self.assertEqual(set(request_diff.STARTUP), set(FRAMEWORKS))


class HonestNumbersTests(unittest.TestCase):
    def test_start_up_keeps_the_faster_of_two_rounds(self):
        times = iter([900.0, 900.0, None, None, 900.0, 900.0, 300.0, None, 300.0, None, 1000.0, 300.0])
        with mock.patch.dict(request_diff._startup, clear=True), mock.patch.object(request_diff, "_startup_ms", lambda fw: next(times)):
            got = request_diff.startup_times()
            self.assertEqual(request_diff.startup_times(), got)  # kept, not measured again
        self.assertEqual(list(got.values()), [300.0, 900.0, 300.0, None, 900.0, 300.0])

    def test_cost_when_no_earlier_run_filled_the_cache(self):
        price = request_diff.MODELS[MODEL]
        cost = metrics([run(1, new=100, read=1000, out=0)] * 2)["cost_per_1k"]
        self.assertAlmostEqual(cost["fresh_cache"], (100 * price["input"] + 1000 * price["cache_write"]) / 1000, places=6)
        plain = metrics([run(1)])["cost_per_1k"]
        self.assertAlmostEqual(plain["fresh_cache"], plain["total"], places=6)

    def test_crashed_runs_count_in_the_cost_of_a_correct_answer(self):
        m = metrics([run(1, new=1000, out=0), run(1, new=3000, out=0, error="boom")])
        self.assertAlmostEqual(m["cost_per_1k_correct"], 4000 * request_diff.MODELS[MODEL]["input"] / 1000, places=6)
        self.assertIsNone(metrics([run(1, error="boom")])["cost_per_1k_correct"])

    def compare(self, gap, questions=20):
        runs = []
        for q in range(questions):
            noise = (q * 37 % 11 - 5) * 20
            for fw, ms in (("plain", 1000 + q), ("crewai", 1000 + q + gap + noise)):
                for repeat in (1, 2):
                    runs.append({**run(ms, framework=fw), "query_id": q, "repeat": repeat})
        return request_diff.analyze(runs)["metrics"]["crewai"]["vs_plain"]

    def test_margin_of_error_separates_real_gaps_from_chance(self):
        big, none = self.compare(500)["wall_ms"], self.compare(0)["wall_ms"]
        self.assertTrue(big["low"] < big["diff"] < big["high"])
        self.assertTrue(big["clear"] and big["low"] > 0)
        self.assertFalse(none["clear"])
        self.assertEqual(self.compare(500), self.compare(500))  # the same file always gives the same numbers

    def test_a_tool_error_that_ends_the_run_is_not_called_hidden(self):
        failed = {"type": "tool_call", "name": "calculator", "args": {}, "is_error": True, "raised": True, "duration_ms": 1, "output": "ValueError: no"}
        for error, stopped in (("ValueError: no", 1), (None, 0)):
            got = request_diff.analyze([{**run(1, error=error), "trace": [failed]}])["error_handling"]["crewai"]
            self.assertEqual((got["count"], got["stopped"], got["examples"][0]["stopped"]), (1, stopped, bool(stopped)))

    def test_no_margin_from_a_few_questions(self):
        self.assertIsNone(self.compare(500, questions=5))


class SafeRunTests(ServerCase):
    def experiment(self, **options):
        exp = request_diff.DiffExperiment(MODEL, options.pop("fake", False), **options)
        request_diff.EXPERIMENTS[exp.id] = exp
        return exp

    def test_stop_button(self):
        exp = self.experiment()

        def one(fw, q, *a, **k):
            if len(exp.runs) == 2:
                self.assertEqual(self.web.post(f"/api/diff/{exp.id}/stop").status_code, 200)
            return finished(fw, q)

        with mock.patch.object(request_diff, "run_one", side_effect=one):
            exp.run()
        self.assertEqual((exp.status, len(exp.runs)), ("stopped", 3))
        saved = json.loads((self.results / f"{exp.id}.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["status"], len(saved["runs"]), saved["stopped_because"]), ("stopped", 3, "you stopped it"))
        self.assertEqual(self.web.post(f"/api/diff/{exp.id}/stop").status_code, 409)
        self.assertEqual(self.web.post("/api/diff/diff_nope/stop").status_code, 404)

    def test_spending_limit(self):
        each = 1000 * request_diff.MODELS[MODEL]["input"] / 1e6 + 100 * request_diff.MODELS[MODEL]["output"] / 1e6
        with mock.patch.object(request_diff, "run_one", side_effect=lambda fw, q, *a, **k: finished(fw, q)):
            exp = self.experiment(max_usd=each * 3.5)
            exp.run()
            self.assertEqual((exp.status, len(exp.runs)), ("stopped", 4))
            self.assertIn("spending limit", exp.meta()["stopped_because"])
            free = self.experiment(max_usd=each * 3.5, fake=True)
            free.run()
            self.assertEqual(free.status, "finished")

    def test_a_limit_is_set_unless_you_choose_another(self):
        self.assertEqual(request_diff.StartRequest(model=MODEL).max_usd, 1)
        self.assertEqual(self.web.post("/api/diff", json={"model": MODEL, "fake": True, "max_usd": 0}).status_code, 422)

    def test_only_this_computer_can_start_or_stop_runs(self):
        body = {"model": MODEL, "fake": True}
        exp = self.experiment()
        clients = {"other host name": TestClient(request_diff.app, base_url="http://evil.example", client=LOCAL),
                   "other computer with a forged name": TestClient(request_diff.app, base_url="http://127.0.0.1", client=("192.168.1.9", 5))}
        for name, web in clients.items():
            with self.subTest(name):
                self.assertEqual(web.post("/api/diff", json=body).status_code, 403)
                self.assertEqual(web.post(f"/api/diff/{exp.id}/stop").status_code, 403)
                self.assertEqual(web.post("/api/key", json={"key": "sk-ant-x"}).status_code, 403)
        self.assertEqual(self.web.post(f"/api/diff/{exp.id}/stop", headers={"origin": "http://evil.example"}).status_code, 403)
        self.assertEqual(self.web.post(f"/api/diff/{exp.id}/stop", headers={"origin": "http://127.0.0.1:8002"}).status_code, 200)

    def test_proxy_only_serves_runs_of_this_program(self):
        self.assertEqual(self.web.post("/proxy/unknown/v1/messages", json={}).status_code, 404)
        self.assertEqual(StandIn.keys, [])

    def test_killed_runs_are_shown_as_interrupted(self):
        exp = request_diff.DiffExperiment(MODEL, True)
        exp.save()
        self.assertEqual(self.web.get(f"/api/diff/{exp.id}").json()["status"], "interrupted")
        self.assertEqual(self.web.get("/api/diffs").json()[0]["status"], "interrupted")
        self.assertEqual({lane["status"] for lane in self.web.get(f"/api/diff/{exp.id}/flow").json()["lanes"]}, {"not run"})
        request_diff.EXPERIMENTS[exp.id] = exp
        self.assertEqual(self.web.get("/api/diffs").json()[0]["status"], "running")

    def test_results_record_the_versions_they_were_made_with(self):
        exp = request_diff.DiffExperiment(MODEL, True)
        exp.save()
        made_with = json.loads((self.results / f"{exp.id}.json").read_text(encoding="utf-8"))["environment"]
        self.assertEqual(made_with["packages"]["anthropic"], request_diff._version("anthropic"))
        self.assertTrue(made_with["python"].startswith("3."))
        self.assertTrue(made_with["system"])


class OlderBenchmarkTests(unittest.TestCase):
    """The two-agent page can also start paid runs, so it gets the same protection."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(benchmark, "RESULTS_DIR", Path(folder.name)), mock.patch.dict(benchmark.EXPERIMENTS, clear=True),
                      mock.patch.object(benchmark.anthropic, "Anthropic")):
            patch.start()
            self.addCleanup(patch.stop)
        self.web = TestClient(benchmark.app, base_url="http://127.0.0.1", client=LOCAL)

    def run_it(self, one, **options):
        exp = benchmark.Experiment(MODEL, 1, False, **options)
        benchmark.EXPERIMENTS[exp.id] = exp
        with mock.patch.object(benchmark, "run_one", side_effect=one), mock.patch.object(benchmark, "summarize", return_value={}), \
             mock.patch.object(benchmark, "runs_csv", return_value=""):
            exp.run()
        return exp

    def test_stop_and_spending_limit(self):
        def stopping(agent, q, *a):
            self.web.post(f"/api/experiments/{next(iter(benchmark.EXPERIMENTS))}/stop")
            return {"agent": agent, "cost_usd": 0.01}

        exp = self.run_it(stopping)
        self.assertEqual((exp.status, len(exp.runs), exp.stopped_because), ("stopped", 2, "you stopped it"))
        benchmark.EXPERIMENTS.clear()
        exp = self.run_it(lambda agent, *a: {"agent": agent, "cost_usd": 0.01}, max_usd=0.03)
        self.assertEqual((exp.status, len(exp.runs)), ("stopped", 4))

    def test_other_computers_are_refused(self):
        other = TestClient(benchmark.app, base_url="http://127.0.0.1", client=("192.168.1.9", 5))
        self.assertEqual(other.post("/api/experiments", json={"model": MODEL, "fake": True}).status_code, 403)

    def test_killed_run_is_interrupted(self):
        exp = benchmark.Experiment(MODEL, 1, True)
        with mock.patch.object(benchmark, "summarize", return_value={}):
            exp.save()
        self.assertEqual(self.web.get(f"/api/experiments/{exp.id}").json()["status"], "interrupted")
        self.assertEqual(self.web.get("/api/results").json()[0]["status"], "interrupted")


class SafeSaveTests(unittest.TestCase):
    def test_being_killed_while_saving_keeps_the_last_saved_results(self):
        def killed_halfway(path, text, **options):
            path.write_bytes(text[:len(text) // 2].encode())
            raise KeyboardInterrupt

        for module, exp in ((benchmark, benchmark.Experiment(MODEL, 1, True)), (request_diff, request_diff.DiffExperiment(MODEL, True))):
            with self.subTest(module.__name__), tempfile.TemporaryDirectory() as folder, \
                 mock.patch.object(module, "RESULTS_DIR", Path(folder)), mock.patch.object(benchmark, "summarize", return_value={}):
                exp.save()
                with mock.patch.object(Path, "write_text", killed_halfway), self.assertRaises(KeyboardInterrupt):
                    exp.save()
                self.assertEqual(json.loads((Path(folder) / f"{exp.id}.json").read_text())["id"], exp.id)


if __name__ == "__main__":
    unittest.main()
