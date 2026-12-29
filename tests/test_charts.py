"""Tests for the README charts. No API calls.

    python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import make_charts

METRICS = {
    "plain": {"extra_first_call_tokens": 0.0,
              "breakdown": {"llm_ms": 4000, "other_api_ms": 0, "tool_ms": 1, "framework_ms": 9}},
    "crewai": {"extra_first_call_tokens": 200.0,
               "breakdown": {"llm_ms": 6000, "other_api_ms": 3000, "tool_ms": 2, "framework_ms": 98}},
}


def bars(svg, cls):
    return [e for e in ET.fromstring(svg).iter() if cls in (e.get("class") or "").split()]


class ChartTests(unittest.TestCase):
    def test_time_chart_segments_are_proportional_and_labelled(self):
        svg = make_charts.time_chart(METRICS, "test run")
        model, extra = bars(svg, "s1"), bars(svg, "s2")
        widths = [float(b.get("data-ms")) for b in model if b.get("data-ms")]
        self.assertEqual(widths, [4000, 6000])
        self.assertEqual([float(b.get("data-ms")) for b in extra if b.get("data-ms")], [3000])  # nothing drawn for zero
        self.assertIn(">4.01 s<", svg)
        self.assertIn(">9.10 s<", svg)
        self.assertIn("test run", svg)

    def test_token_chart_labels(self):
        svg = make_charts.token_chart(METRICS, "test run")
        self.assertIn(">+200<", svg)
        self.assertIn(">0<", svg)

    def test_failed_framework_is_left_out(self):
        broken = {**METRICS, "adk": {"extra_first_call_tokens": None, "breakdown": dict.fromkeys(
            ("llm_ms", "other_api_ms", "tool_ms", "framework_ms"))}}
        for chart in (make_charts.time_chart, make_charts.token_chart):
            self.assertNotIn("Google ADK", chart(broken, "x"))

    def test_dry_run_results_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diff_x.json"
            path.write_text('{"fake": true, "status": "finished", "runs": []}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                make_charts.load(path)


if __name__ == "__main__":
    unittest.main()
