import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import neuroverify as nv
import pipeline_v2 as v2

PROBLEM = {"premises": ["All players are athletes.", "Ali plays."],
           "conclusion": "Ali is an athlete.", "label": "HIDDEN", "premises-FOL": ["SECRET"]}
GOOD = {"p1": "(forall ((x E)) (=> (Player x) (Athlete x)))",
        "p2": "(Player ali)", "claim": "(Athlete ali)", "label": "True"}


class V2Tests(unittest.TestCase):
    def test_schema_and_visibility(self):
        calls = []
        def ask(prompt, fmt):
            calls.append((prompt, fmt))
            return json.dumps(GOOD)
        row = v2.evaluate(PROBLEM, ask)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1], "json")
        self.assertEqual(calls[1][1]["required"], ["p1", "p2", "claim", "label"])
        for prompt, _ in calls:
            self.assertNotIn("HIDDEN", prompt)
            self.assertNotIn("SECRET", prompt)
        self.assertEqual(row["feedback"], "True")
        self.assertFalse(row["retried"])

    def test_strict_fields(self):
        for obj in (dict(GOOD, p3="true"), dict(GOOD, label="maybe"),
                    dict(GOOD, p1=None), {}, [], "bad"):
            self.assertEqual(v2.verify_numbered(json.dumps(obj), 2)[0], "Failure")

    def test_preserve_usable_first(self):
        responses = iter([GOOD, dict(GOOD, label="False"), {}])
        row = v2.evaluate(PROBLEM, lambda *_: json.dumps(next(responses)))
        self.assertEqual((row["z3"], row["retry_prediction"], row["feedback"]),
                         ("True", "Failure", "True"))
        self.assertTrue(row["fallback"])
        self.assertIn("Counterexample", row["diagnostic"])

    def test_field_repair_preserves_binders(self):
        for name in ("(ali E)", "(E ali)", "(ali)"):
            obj = dict(GOOD, p2=f"(Player {name})")
            answer, _, repair = v2.verify_numbered(json.dumps(obj), 2)
            self.assertEqual(answer, "True")
            self.assertEqual(repair["premises"], [GOOD["p1"], GOOD["p2"]])

    def test_retry_scope_and_budget(self):
        responses = iter([GOOD, dict(GOOD, p2="(Player x)"), GOOD])
        prompts = []
        def ask(prompt, fmt):
            prompts.append(prompt)
            return json.dumps(next(responses))
        row = v2.evaluate(PROBLEM, ask)
        self.assertEqual((row["z3"], row["feedback"]), ("Failure", "True"))
        self.assertIn("outside its binder", prompts[-1])
        self.assertEqual(len(prompts), 3)

    def test_reject_unsafe_or_ambiguous(self):
        for formula in ("(Player ali) (assert false)", "(Player (x E))", "(Player x)",
                        "(Player (SomeFunction ali))", "(Player ali", "(Player (not (Player ali)))"):
            answer, _, repair = v2.verify_numbered(json.dumps(dict(GOOD, p2=formula)), 2)
            self.assertEqual((answer, repair), ("Failure", None))

    def test_contradictions_stay_failed(self):
        bad = dict(GOOD, p1="(not (Player ali))")
        answer, trace, repair = v2.verify_numbered(json.dumps(bad), 2)
        self.assertEqual((answer, repair), ("Failure", None))
        self.assertIn("contradict", trace)

    def test_no_overwrite_of_valid_input(self):
        obj = dict(GOOD, claim="(Reads ali)", label="Unknown")
        answer, trace, repair = v2.verify_numbered(json.dumps(obj), 2)
        self.assertEqual((answer, trace, repair), ("Unknown", "", None))
        self.assertEqual(v2.choose("True", "False"), "False")
        self.assertEqual(v2.choose("Failure", "Failure"), "Failure")

    def test_pilot_resume(self):
        def mock_request(url, payload=None):
            if url == "/api/tags":
                return {"models":[{"name":nv.MODEL, "digest":"test"}]}
            if url == "/api/version":
                return {"version":"test"}
            return {"message":{"content":json.dumps(GOOD)}}
        with tempfile.TemporaryDirectory() as directory, patch.object(nv, "ollama", side_effect=mock_request) as api:
            path = Path(directory)
            (path / "folio-train.jsonl").write_text(json.dumps(dict(PROBLEM, label="True")))
            folder = v2.run(1, directory=path, cache=path)
            self.assertTrue((folder / "metrics.csv").exists())
            count = api.call_count
            v2.run(1, directory=path, cache=path)
            self.assertEqual(api.call_count-count, 2)
            with patch.object(nv, "OPTIONS", {"seed": 10}):
                with self.assertRaises(ValueError):
                    v2.run(1, directory=path, cache=path)


if __name__ == "__main__":
    unittest.main()
