import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import neuroverify as nv

PROBLEM = {"premises": ["All players are athletes.", "Ali is a player."],
           "conclusion": "Ali is an athlete."}
EXAMPLE = {"constants": ["ali"], "predicates": {"Player": 1, "Athlete": 1},
           "premises": ["(forall ((x E)) (=> (Player x) (Athlete x)))", "(Player ali)"],
           "claim": "(Athlete ali)", "label": "True"}


class PipelineTests(unittest.TestCase):
    def test_legacy_data(self):
        with tempfile.TemporaryDirectory() as cache:
            row = dict(PROBLEM, label="Uncertain", **{"premises-FOL": ["hidden"]})
            (Path(cache) / "folio-validation.jsonl").write_text(json.dumps(row))
            rows, _ = nv.dataset("validation", Path(cache))
            self.assertEqual(rows, [("validation-1", PROBLEM, "Unknown")])

    def test_only_one_term(self):
        for value in ["(Player ali) (assert false)", "(Player ali", "true ;test", ")("]:
            with self.assertRaises(ValueError):
                nv.expression(value)
        self.assertIn("(assert (Athlete ali))", nv.formulas(EXAMPLE, 2))

    def test_retry_budget(self):
        calls = []
        def ask(prompt):
            calls.append(prompt)
            return '{"label":"False"}'
        result = nv.evaluate(PROBLEM, ask, lambda raw, n: ("Failure", "parse error"))
        self.assertEqual(len(calls), 3)
        self.assertIn("parse error", calls[-1])
        self.assertEqual(result["feedback"], "Failure")

    def test_first_pass_reuse(self):
        result = nv.evaluate(PROBLEM, lambda prompt: '{"label":"True"}',
                                 lambda raw, n: ("True", ""))
        self.assertFalse(result["retried"])
        self.assertEqual(result["z3_seconds"], result["feedback_seconds"])

    def test_failure_denominator(self):
        records = []
        for prediction in ["True", "Failure"]:
            row = nv.evaluate(PROBLEM, lambda prompt: '{"label":"True"}',
                              lambda raw, n: (prediction, ""))
            records.append(dict(row, gold="True"))
        metric = nv.summary(records)[1]
        self.assertEqual((metric["accuracy"], metric["failures"]), (0.5, 1))


@unittest.skipUnless(importlib.util.find_spec("z3"), "Install z3-solver")
class SolverTests(unittest.TestCase):
    def test_parser_errors_do_not_leak_between_examples(self):
        broken = dict(EXAMPLE, claim="(Athlete x)")
        self.assertEqual(nv.verify(json.dumps(broken), 2)[0], "Failure")
        self.assertEqual(nv.verify(json.dumps(EXAMPLE), 2), ("True", ""))

    def test_inferred_symbols(self):
        obj = {"premises": ["(Likes sam pat)"], "claim": "(Likes sam pat)"}
        self.assertEqual(nv.verify(json.dumps(obj), 1), ("True", ""))

    def test_three_outcomes(self):
        for fact, claim, expected in [
            ("(Player ali)", "(Athlete ali)", "True"),
            ("(Player ali)", "(not (Athlete ali))", "False"),
            ("(Athlete ali)", "(Player ali)", "Unknown"),
        ]:
            obj = dict(EXAMPLE, premises=[EXAMPLE["premises"][0], fact],
                       claim=claim, label=expected)
            self.assertEqual(nv.verify(json.dumps(obj), 2), (expected, ""))

    def test_contradiction(self):
        obj = dict(EXAMPLE, premises=["(Player ali)", "(not (Player ali))"])
        self.assertEqual(nv.verify(json.dumps(obj), 2)[0], "Failure")

    def test_counterexample(self):
        obj = dict(EXAMPLE, label="False")
        status, trace = nv.verify(json.dumps(obj), 2)
        self.assertEqual(status, "True")
        self.assertIn("Counterexample", trace)

    def test_repair(self):
        responses = iter(['{"label":"True"}', "bad JSON", json.dumps(EXAMPLE)])
        row = nv.evaluate(PROBLEM, lambda prompt: next(responses))
        self.assertEqual((row["cot"], row["z3"], row["feedback"]),
                         ("True", "Failure", "True"))


if __name__ == "__main__":
    unittest.main()
