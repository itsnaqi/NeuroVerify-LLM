import json
from pathlib import Path
import unittest

from audit import category, replay
from pipeline_v2 import verify_numbered, choose


class AuditTests(unittest.TestCase):
    def test_generation_and_logic_errors_are_distinct(self):
        self.assertEqual(category("Failure", "Translation error: Expecting value",
                                  "Ollama generation failed: token repeat limit reached"),
                         "generation_aborted")
        self.assertEqual(category("Failure", "The translated premises contradict each other.", "{}"),
                         "inconsistent")
        self.assertEqual(category("Unknown", "Counterexample", "{}"), "answered")

    def test_replay_stops_on_unexpected_result(self):
        raw = json.dumps({"premises":["(Reads jo)"], "claim":"(Reads jo)"})
        with self.assertRaises(ValueError):
            replay(raw, 1, "False")

    def test_saved_pilot_predictions(self):
        folder = Path(__file__).resolve().parent / "results/v2-train-3-42"
        for key in json.loads((folder / "config.json").read_text())["examples"]:
            with self.subTest(key=key):
                row = json.loads((folder / (key + ".json")).read_text())
                count = len(json.loads(row["translation_raw"])) - 2
                first, diagnostic, _ = verify_numbered(row["translation_raw"], count)
                self.assertEqual(first, row["z3"])
                self.assertEqual(bool(diagnostic), row["retried"])
                retry = None
                if row["retried"]:
                    retry, _, _ = verify_numbered(row["retry_raw"], count)
                self.assertEqual(retry, row["retry_prediction"])
                self.assertEqual(choose(first, retry), row["feedback"])
