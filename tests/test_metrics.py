"""Tests for the headline metrics: p50, p95, tokens and cost per 1,000 runs. No API calls.

    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import request_diff


def run(wall_ms, new=1000, write=0, read=0, out=100, error=None, framework="crewai"):
    request = {"method": "POST", "path": "/v1/messages", "body": {"messages": [{"role": "user", "content": "hi"}]}, "latency_ms": 1,
               "input_tokens": new, "cache_write_tokens": write, "cache_read_tokens": read, "output_tokens": out}
    return {"framework": framework, "query_id": 1, "repeat": 1, "model": "claude-haiku-5-5", "answer": "", "error": error,
            "correct": not error, "checks": [], "wall_ms": wall_ms, "tools_used": [], "trace": [], "requests": [request]}


def metrics(runs, framework="crewai"):
    return request_diff.analyze(runs)["metrics"][framework]


class LatencyTests(unittest.TestCase):
    def test_p50_and_p95_leave_out_the_first_run(self):
        m = metrics([run(99_999)] + [run(ms) for ms in range(100, 2100, 100)])  # 20 runs after the slow first one
        self.assertEqual(m["median_wall_ms"], 1050)
        self.assertEqual(m["p95_wall_ms"], 1900)

    def test_p95_needs_twenty_runs(self):
        self.assertIsNone(metrics([run(1)] * 20)["p95_wall_ms"])  # 19 after the first
        self.assertIsNotNone(metrics([run(1)] * 21)["p95_wall_ms"])


class CostTests(unittest.TestCase):
    def test_cost_per_thousand_runs_by_token_type(self):
        m = metrics([run(1, new=1000, write=200, read=5000, out=600)] * 2)
        price = request_diff.MODELS["claude-haiku-5-5"]
        want = {"input": 1000 * price["input"], "cache_write": 200 * price["cache_write"],
                "cache_read": 5000 * price["cache_read"], "output": 600 * price["output"]}
        for kind, dollars_per_million in want.items():
            self.assertAlmostEqual(m["cost_per_1k"][kind], dollars_per_million / 1000, places=6)
        self.assertAlmostEqual(m["cost_per_1k"]["total"], sum(want.values()) / 1000, places=5)
        self.assertAlmostEqual(m["cost_per_1k"]["without_cache"], (6200 * price["input"] + 600 * price["output"]) / 1000, places=6)

    def test_without_caching_nothing_is_saved(self):
        cost = metrics([run(1)])["cost_per_1k"]
        self.assertAlmostEqual(cost["total"], cost["without_cache"], places=6)

    def test_crashed_runs_and_missing_frameworks(self):
        m = metrics([run(1, out=100), run(1, out=9999, error="boom")])
        self.assertAlmostEqual(m["cost_per_1k"]["output"], 100 * 0.5 / 1000, places=6)
        self.assertEqual(m["success_rate"], 50.0)
        self.assertIsNone(metrics([run(1, error="boom")])["cost_per_1k"])
        empty = metrics([run(1)], "adk")
        self.assertIsNone(empty["cost_per_1k"])
        self.assertIsNone(empty["success_rate"])


if __name__ == "__main__":
    unittest.main()
