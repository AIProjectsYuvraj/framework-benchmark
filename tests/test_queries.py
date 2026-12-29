"""Tests for the query set, its answer checks and its dry-run scripts. No API calls.

    python -m unittest discover -s tests -v
"""

import json
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmark
import request_diff
import simple_agent

MILE, POUND, GALLON = 1.609344, 0.45359237, 3.785411784
TRIP_KM = 310 + 185 * MILE + 240
UNPAID = 480 + 2310 + 760
BALANCE = 5400 - 1275 - 640 - 88 + 950

# Worked out here from the seed notes, independently of the values in queries.json.
EXPECTED_NUMBERS = {
    1: [TRIP_KM],
    2: [TRIP_KM * 7.2 / 100 / GALLON * 3.60],
    3: [185 * POUND + 110 + 315 * POUND],
    4: [315 * POUND / 82],
    5: [UNPAID],
    6: [UNPAID * 1.03 - 2000],
    7: [BALANCE],
    8: [BALANCE / 1.08],
    9: [0.5 / 4 * 10 / POUND],
    10: [1.2 / 4 * 6 / GALLON, (350 - 32) * 5 / 9],
    11: [(5 + 5 + 10 + 12 + 15) / 5],
    15: [4 * 30 * 85 * 9 * 0.875],
    16: [123456 * 789],
    17: [2000 * (1 + 0.045 / 12) ** 84],
    19: [2 * 2000 * 0.22],
    20: [310 / 1.852],
    21: [-40],
    23: [UNPAID - 2310],
    25: [52 / (10 / MILE)],
    26: [15 * GALLON / 7.2 * 100],
    28: [(date(2030, 6, 30) - date(2026, 3, 2)).days],
    29: [82 / (71 * 0.0254) ** 2],
    30: [(BALANCE + UNPAID - 3 * 2000) / 1.27],
}


class NotesCase(unittest.TestCase):
    def setUp(self):
        self.notes = Path(tempfile.mkdtemp(prefix="test_notes_"))
        self.addCleanup(shutil.rmtree, self.notes, ignore_errors=True)
        shutil.copytree(benchmark.FIXTURES, self.notes, dirs_exist_ok=True)

    def check(self, check, answer=""):
        return benchmark.evaluate({"checks": [check]}, answer, [], self.notes)[0]


class QuerySetTests(NotesCase):
    def test_thirty_queries_with_unique_ids_and_scripts(self):
        ids = [q["id"] for q in benchmark.QUERIES]
        self.assertEqual(ids, list(range(1, 31)))
        self.assertEqual(set(benchmark.FAKE_SCRIPTS), set(ids))
        self.assertFalse(set(ids) & {q["id"] for q in request_diff.STRESS_QUERIES})

    def test_queries_need_several_steps(self):
        known = set(simple_agent.TOOL_FUNCTIONS)
        for q in benchmark.QUERIES:
            with self.subTest(q=q["id"]):
                self.assertTrue(q["checks"])
                self.assertLessEqual(set(q["expected_tools"]), known)
        cross = [q for q in benchmark.QUERIES if len(q["expected_tools"]) >= 2]
        self.assertGreaterEqual(len(cross), 26)

    def test_note_names_follow_the_save_tool_rule(self):
        # save_note tells the model "letters and digits only", so a name with a dash contradicts the tool.
        names = {p.stem for p in benchmark.FIXTURES.glob("*.txt")}
        names |= {c["name"] for q in benchmark.QUERIES for c in q["checks"] if "name" in c}
        names |= {a["name"] for steps, _ in benchmark.FAKE_SCRIPTS.values() for s in steps for _, a in s if "name" in a}
        self.assertEqual([n for n in sorted(names) if not n.isalnum()], [])

    def test_expected_numbers_are_right(self):
        for q in benchmark.QUERIES:
            keys = [c for c in q["checks"] if c["type"] in ("contains_number", "note_number")
                    and not isinstance(c["value"], str)]
            with self.subTest(q=q["id"]):
                self.assertEqual(bool(keys), q["id"] in EXPECTED_NUMBERS)
                for want in EXPECTED_NUMBERS.get(q["id"], []):
                    self.assertTrue(any(abs(c["value"] - want) <= c["tolerance"] for c in keys), (want, keys))
                for c in keys:
                    self.assertTrue(any(abs(c["value"] - w) <= c["tolerance"] for w in EXPECTED_NUMBERS[q["id"]]), c)

    def test_doing_nothing_fails_every_query(self):
        # Echoing the question and every seed note must not pass: the answer has to be worked out.
        dump = " ".join(p.read_text(encoding="utf-8") for p in sorted(benchmark.FIXTURES.glob("*.txt")))
        for q in benchmark.QUERIES:
            for answer in ("", q["text"] + " " + dump):
                with self.subTest(q=q["id"], echoed=bool(answer)):
                    self.assertFalse(benchmark.evaluate(q, answer, [], self.notes)[0])


class ScriptedRunTests(unittest.TestCase):
    """Each scripted solution goes through both real agents and the real tools, and must pass."""

    def test_reference_solutions_pass_on_both_agents(self):
        with mock.patch.object(benchmark.time, "sleep"), mock.patch("builtins.print"):
            client = benchmark.FakeClient()
            client.rng.random = lambda: 1.0  # no random detours
            for q in benchmark.QUERIES:
                for agent in benchmark.AGENTS:
                    with self.subTest(q=q["id"], agent=agent):
                        run = benchmark.run_one(agent, q, 1, "claude-haiku-5-5", client)
                        self.assertIsNone(run["error"])
                        self.assertTrue(run["correct"], (run["answer"], run["checks"]))
                        self.assertTrue(run["tools_match"], (run["tools_used"], run["tools_expected"]))
                        self.assertFalse(run["hit_turn_limit"])
                        self.assertLess(run["llm_calls"], simple_agent.MAX_TURNS - 1)


class CheckTests(NotesCase):
    def test_note_number(self):
        check = {"type": "note_number", "name": "x", "value": 3550, "tolerance": 0.5}
        self.assertFalse(self.check(check))  # note missing
        for text, ok in (("3550", True), ("$3,550", True), ("3551", False), ("480 + 3070 = 3550", False), ("n/a", False)):
            with self.subTest(text=text):
                (self.notes / "x.txt").write_text(text, encoding="utf-8")
                self.assertEqual(self.check(check), ok)

    def test_note_lacks(self):
        check = {"type": "note_lacks", "name": "x", "any": ["Wed"]}
        self.assertFalse(self.check(check))  # a missing note is not a pass
        (self.notes / "x.txt").write_text("Mon, Tue", encoding="utf-8")
        self.assertTrue(self.check(check))
        (self.notes / "x.txt").write_text("Mon, wed", encoding="utf-8")
        self.assertFalse(self.check(check))

    def test_date_templates(self):
        now = datetime(2026, 12, 23, 9, 0)
        self.assertEqual(benchmark.fill("{today} {weekday} {days_until:2026-12-31}", now), "2026-12-23 Wednesday 8")
        self.assertEqual(benchmark.fill("a {brace}", now), "a {brace}")
        days = (date(2030, 6, 30) - date.today()).days
        check = {"type": "contains_number", "value": "{days_until:2030-06-30}", "tolerance": 0}
        self.assertTrue(self.check(check, f"{days:,} days"))
        self.assertFalse(self.check(check, f"{days + 1} days"))

    def test_typographic_minus_and_apostrophe(self):
        self.assertTrue(self.check({"type": "contains_number", "value": -40, "tolerance": 0}, "It is \u221240 degrees"))
        self.assertFalse(self.check({"type": "contains_number", "value": -40, "tolerance": 0}, "It is 40 degrees"))
        self.assertTrue(self.check({"type": "graceful_error"}, "That note doesn\u2019t exist"))


class RescoreTests(unittest.TestCase):
    def test_note_and_date_checks_are_left_alone(self):
        by_type = {
            "note_number": {"type": "note_number", "name": "x", "value": 1, "tolerance": 0},
            "note_lacks": {"type": "note_lacks", "name": "x", "any": ["a"]},
            "note_written": {"type": "note_written", "name": "x", "contains": "a"},
            "date": {"type": "contains_number", "value": "{days_until:2030-06-30}", "tolerance": 0},
        }
        for name, check in by_type.items():
            with self.subTest(name=name):
                self.assertFalse(request_diff.can_rescore({"checks": [check]}))
        self.assertTrue(request_diff.can_rescore({"checks": [{"type": "contains_number", "value": 1, "tolerance": 0}]}))

    def test_answers_to_a_different_question_are_left_alone(self):
        # Result files saved with the old query set reuse ids 1-10 for other questions.
        q = next(q for q in benchmark.QUERIES if request_diff.can_rescore(q))
        body = {"messages": [{"role": "user", "content": "What is the capital of France?"}]}
        run = {"framework": "plain", "query_id": q["id"], "answer": "Paris", "error": None, "correct": True,
               "checks": ["PASS: old"], "tools_used": [],
               "requests": [{"method": "POST", "path": "/v1/messages", "body": body}]}
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            path = Path(folder) / "diff_old.json"
            path.write_text(json.dumps({"runs": [run]}), encoding="utf-8")
            request_diff.rescore_file(path)
            self.assertTrue(json.loads(path.read_text(encoding="utf-8"))["runs"][0]["correct"])


if __name__ == "__main__":
    unittest.main()
