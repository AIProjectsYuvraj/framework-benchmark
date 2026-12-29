"""Tests for custom tool packs. No API calls: the end-to-end test uses the proxy's scripted replies.

    python -m unittest discover -s tests -v
"""

import contextlib
import inspect
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_pack
import request_diff
import tool_pack

SHOP = ROOT / "packs" / "shop"
GOOD_TOOL = '''def double(x: int) -> int:
    """Double a number.

    Args:
        x: The number
    """
    return x * 2
'''
GOOD_QUESTION = {"text": "What is twice 21?", "expected": "42",
                 "checks": [{"type": "contains_number", "value": 42, "tolerance": 0}],
                 "example": {"calls": [{"tool": "double", "args": {"x": 21}, "returns": "42"}], "answer": "It is 42."}}


class PackCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, tools=GOOD_TOOL, questions=None, **changes):
        (self.folder / "tools.py").write_text(tools, encoding="utf-8")
        if questions is None:
            questions = json.dumps([{**GOOD_QUESTION, **changes}])
        (self.folder / "questions.json").write_text(questions, encoding="utf-8")

    def problems(self, timeout=30.0):
        """Everything wrong with the pack, as one string."""
        try:
            pack = tool_pack.load_pack(self.folder)
        except tool_pack.PackError as exc:
            return "\n".join(exc.problems)
        with contextlib.redirect_stdout(io.StringIO()):
            return "\n".join(check_pack.check_examples(pack, timeout))


class LoadTests(PackCase):
    def test_shop_example_is_valid(self):
        pack = tool_pack.load_pack(SHOP)
        self.assertEqual([t["name"] for t in pack.definitions], ["get_order", "find_orders", "refund_order"])
        self.assertEqual(pack.warnings, [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_pack.check_examples(pack), [])

    def test_question_ids_do_not_clash_with_the_built_in_ones(self):
        ids = {q["id"] for q in tool_pack.load_pack(SHOP).questions}
        self.assertEqual(len(ids), 4)
        self.assertFalse(ids & {q["id"] for q in request_diff.QUERIES + request_diff.STRESS_QUERIES})

    def test_a_good_pack_has_no_problems(self):
        self.write()
        self.assertEqual(self.problems(), "")

    def test_tool_mistakes_are_reported_with_their_line(self):
        cases = {
            "no type hint": ('X = 1\ndef double(x):\n    """Double."""\n    return x\n', ["tools.py:2", "double", "x", "type hint"]),
            "no docstring": ("def double(x: int):\n    return x\n", ["tools.py:1", "docstring"]),
            "async": ('async def double(x: int):\n    """Double."""\n    return x\n', ["tools.py:1", "async"]),
            "varargs": ('def double(*x: int):\n    """Double."""\n    return x\n', ["tools.py:1", "*x"]),
            "syntax": ("X = 1\ndef double(:\n", ["tools.py:2", "SyntaxError"]),
            "crashes on import": ("X = 1\nY = X / 0\n", ["tools.py:2", "ZeroDivisionError"]),
            "no tools": ("def _hidden(): pass\n", ["no tools"]),
        }
        for name, (code, expected) in cases.items():
            with self.subTest(name):
                self.write(tools=code)
                found = self.problems()
                for text in expected:
                    self.assertIn(text, found)

    def test_missing_files(self):
        self.assertIn("tools.py", self.problems())
        self.assertIn("questions.json", self.problems())

    def test_question_mistakes(self):
        cases = {
            "unknown check": ({"checks": [{"type": "contians_text"}]}, "contians_text"),
            "note check": ({"checks": [{"type": "note_written", "name": "a", "contains": "b"}]}, "note_written"),
            "missing field": ({"checks": [{"type": "contains_number", "value": 1}]}, "tolerance"),
            "bad regex": ({"checks": [{"type": "regex", "pattern": "("}]}, "pattern"),
            "no checks": ({"checks": []}, "checks"),
            "no example": ({"example": None}, "example"),
            "unknown tool in example": ({"example": {"calls": [{"tool": "triple", "args": {}}], "answer": "42"}}, "triple"),
            "unknown tool in check": ({"checks": [{"type": "tool_called", "tool": "triple"}]}, "triple"),
        }
        for name, (change, expected) in cases.items():
            with self.subTest(name):
                self.write(**change)
                self.assertIn(expected, self.problems())
        self.write(questions='[\n{"text": }\n]')
        self.assertIn("questions.json:2", self.problems())

    def test_unused_tool_is_a_warning(self):
        self.write(tools=GOOD_TOOL + '\n\ndef spare() -> str:\n    """Never used."""\n    return ""\n')
        self.assertIn("spare", " ".join(tool_pack.load_pack(self.folder).warnings))


class ExampleTests(PackCase):
    def example(self, **call):
        return {"calls": [{"tool": "double", "args": {"x": 21}, **call}], "answer": "It is 42."}

    def test_wrong_result_is_reported(self):
        self.write(example=self.example(returns="43"))
        self.assertIn("double", self.problems())
        self.assertIn("43", self.problems())

    def test_unexpected_and_missing_exceptions(self):
        self.write(tools=GOOD_TOOL.replace("return x * 2", "return x / 0"))
        found = self.problems()
        self.assertIn("ZeroDivisionError", found)
        self.assertIn("tools.py:7", found)
        self.write(example=self.example(raises="too big"))
        self.assertIn("too big", self.problems())

    def test_slow_tool_is_stopped(self):
        self.write(tools=GOOD_TOOL.replace("return x * 2", "import time; time.sleep(3)"))
        self.assertIn("0.2 seconds", self.problems(timeout=0.2))

    def test_example_answer_must_pass(self):
        self.write(example={"calls": [], "answer": "It is 41."})
        self.assertIn("example answer", self.problems())

    def test_checks_that_prove_nothing_are_refused(self):
        self.write(checks=[{"type": "no_crash"}])
        self.assertIn("empty answer", self.problems())
        self.write(checks=[{"type": "contains_number", "value": 21, "tolerance": 0}],
                   example={"calls": [], "answer": "21"})
        self.assertIn("repeating the question", self.problems())


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        self.pack = tool_pack.load_pack(SHOP)

    def test_every_run_starts_with_fresh_data(self):
        first, second = self.pack.toolkit(), self.pack.toolkit()
        self.assertEqual(first.run("refund_order", {"order_id": "B02", "amount": 45.25}, None)[1], False)
        self.assertIn("refunded", first.run("get_order", {"order_id": "B02"}, None)[0])
        self.assertIn("delivered", second.run("get_order", {"order_id": "B02"}, None)[0])

    def test_plain_loop_gets_error_text(self):
        kit = self.pack.toolkit()
        self.assertEqual(kit.run("get_order", {"order_id": "Z99"}, None), ("error: no order Z99", True))
        self.assertTrue(kit.run("nope", {}, None)[1])
        self.assertTrue(kit.run("get_order", {"wrong": 1}, None)[1])

    def test_framework_functions_keep_their_signature_and_are_recorded(self):
        trace = []
        get_order = self.pack.toolkit().functions(None, trace, True)[0]
        self.assertEqual(get_order.__name__, "get_order")
        self.assertEqual(list(inspect.signature(get_order).parameters), ["order_id"])
        self.assertIn("Look up one order", get_order.__doc__)
        self.assertEqual(json.loads(get_order(order_id="A17"))["status"], "shipped")  # same text for every framework
        with self.assertRaises(ValueError):
            get_order(order_id="Z99")
        self.assertEqual([(t["name"], t["is_error"], t["raised"]) for t in trace],
                         [("get_order", False, False), ("get_order", True, True)])

    def test_errors_can_be_returned_as_text(self):
        get_order = self.pack.toolkit().functions(None, [], False)[0]
        self.assertEqual(get_order(order_id="Z99"), "error: no order Z99")


class ScoringTests(unittest.TestCase):
    def score(self, check, trace):
        return request_diff.evaluate_run({"checks": [check]}, "done", [t["name"] for t in trace], Path(), None, False, trace)[0]

    def test_tool_called(self):
        call = {"type": "tool_call", "name": "refund_order", "args": {"order_id": "b02", "amount": "45.250"}, "is_error": False}
        check = {"type": "tool_called", "tool": "refund_order", "args": {"order_id": "B02", "amount": 45.25}}
        self.assertTrue(self.score(check, [call]))
        self.assertFalse(self.score(check, []))
        self.assertFalse(self.score(check, [{**call, "is_error": True}]))
        self.assertFalse(self.score(check, [{**call, "args": {"order_id": "B02", "amount": 4}}]))

    def test_failure_labels(self):
        raised = {"type": "tool_call", "name": "get_order", "is_error": True, "raised": True, "output": "ValueError: no order Z99"}
        base = {"framework": "adk", "correct": False, "error": None, "trace": [], "requests": []}
        call = {"method": "POST", "path": "/v1/messages"}
        cases = {
            None: {"correct": True},
            "tool": {"error": "ValueError: no order Z99", "trace": [raised]},
            "framework": {"error": "KeyError: 'x'"},
            "api": {"error": "AuthenticationError: 401", "requests": [{**call, "error": "invalid x-api-key"}]},
            "cut off": {"requests": [{**call, "stop_reason": "max_tokens"}]},
            "answer": {"trace": [raised]},
        }
        for kind, change in cases.items():
            with self.subTest(kind=kind):
                found = request_diff.failure({**base, **change})
                self.assertEqual(found and found["kind"], kind)
        self.assertIn("get_order", request_diff.failure({**base, **cases["tool"]})["detail"])


class ServerTests(unittest.TestCase):
    def test_unknown_suite_is_refused(self):
        with self.assertRaises(HTTPException) as caught:
            request_diff.start(request_diff.StartRequest(model="claude-haiku-5-5", fake=True, suite="nope"))
        self.assertEqual(caught.exception.status_code, 400)

    def test_saved_custom_results_open_without_the_pack(self):
        question = tool_pack.load_pack(SHOP).questions[0]
        run = {"framework": "plain", "query_id": question["id"], "answer": "x", "error": None, "correct": False, "checks": [],
               "wall_ms": 1, "tools_used": [], "trace": [], "requests": [], "model": "claude-haiku-5-5"}
        saved = {"id": "diff_x", "suite": "custom", "pack": "shop", "queries": [question], "status": "finished", "runs": [run]}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(request_diff, "RESULTS_DIR", Path(folder)):
            (Path(folder) / "diff_x.json").write_text(json.dumps(saved), encoding="utf-8")
            body = json.loads(request_diff.get_diff("diff_x").body)
        self.assertEqual(body["analysis"]["per_query"][0]["text"], question["text"])
        self.assertEqual(body["analysis"]["rows"][0]["failure"]["kind"], "answer")


class EndToEndTests(unittest.TestCase):
    def test_shop_runs_in_all_six_frameworks(self):
        pack = tool_pack.load_pack(SHOP)
        with contextlib.redirect_stdout(io.StringIO()):
            runs = check_pack.dry_run(pack, pack.questions)
        self.assertEqual(len(runs), 6 * 4)
        failed = {(r["framework"], r["query_id"] - pack.questions[0]["id"], request_diff.failure(r)["kind"])
                  for r in runs if not r["correct"]}
        # These two end the run when a tool raises: a finding, not a pack problem
        self.assertEqual(failed, {("langchain", 3, "tool"), ("adk", 3, "tool")})
        refunds = [t for r in runs for t in r["trace"] if t.get("name") == "refund_order"]
        self.assertEqual([t["is_error"] for t in refunds], [False] * 6)


if __name__ == "__main__":
    unittest.main()
