"""Tests cho các script phân tích sau feedback 2 (không gọi API)."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from _helpers import PROJECT_ROOT


def load(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "evaluation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def action(t, c=None, d=None):
    return {"action_type": t, "concept": c, "difficulty": d}


def scenario(sid, prefs, last_correct=True, last_diff="Medium"):
    return {
        "id": sid, "description": sid,
        "learner_state": {"mastery": {"X": 0.5}},
        "context": {"focus_concept": "X", "last_correct": last_correct,
                    "last_action": action("ASK", "X", last_diff)},
        "expert_labels": [{"annotator": f"A{i + 1}", "preferred_actions": [p], "acceptable_actions": [], "notes": ""}
                          for i, p in enumerate(prefs)],
    }


def record(sid, policy, dec, acceptable, run=0):
    return {"scenario": sid, "run": run, "policy": policy, "valid": True, "decision": {**dec, "rationale": "r"},
            "agreement": {"exact": acceptable, "acceptable": acceptable, "type": 1.0}, "flags": []}


class TestAnalyzeDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load("analyze_decisions")

    def test_classify(self):
        esc = scenario("S1", [action("ASK", "X", "Medium")] * 2)
        self.assertEqual(self.m.classify(esc, action("ASK", "X", "Hard")), "escalate_difficulty")
        rev = scenario("S2", [action("REVIEW_PREREQUISITE", "P")] * 2)
        self.assertEqual(self.m.classify(rev, action("EXPLAIN", "X")), "skip_prerequisite")
        split = scenario("S3", [action("ASK", "X", "Medium"), action("ADVANCE", "Y")])
        self.assertEqual(self.m.classify(split, action("ADVANCE", "Y")), "annotator_split")

    def test_analyze_finds_stable_failures_and_escalation(self):
        scs = {"S1": scenario("S1", [action("ASK", "X", "Medium")] * 2),
               "S2": scenario("S2", [action("ASK", "X", "Medium")] * 2)}
        recs = [record("S1", "llm", action("ASK", "X", "Hard"), 0.0, r) for r in range(3)]
        recs += [record("S2", "llm", action("ASK", "X", "Medium"), 1.0, r) for r in range(3)]
        recs += [record(s, "rule_based", action("ASK", "X", "Medium"), 1.0) for s in scs]
        a = self.m.analyze({"records": recs}, scs)
        self.assertEqual([f["scenario"] for f in a["failures"]], ["S1"])
        self.assertEqual(a["categories"]["escalate_difficulty"]["count"], 1)
        esc = a["difficulty_escalation_after_correct"]
        self.assertAlmostEqual(esc["llm"]["rate"], 0.5)
        self.assertAlmostEqual(esc["rule_based"]["rate"], 0.0)
        self.assertIn("S1", self.m.to_markdown(a))

    def test_main_on_saved_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fa"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.m.main(["--out", str(out)]), 0)
            data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(data["n_failures"], 9)


class TestAnalyzeLearning(unittest.TestCase):
    def test_main_on_saved_results(self):
        m = load("analyze_learning")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mech"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(m.main(["--out", str(out)]), 0)
            data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            x1 = data["x1"]
            self.assertEqual(x1["llm"]["n"], 18)
            self.assertLess(x1["llm"]["touched"], x1["rule_based"]["touched"])
            self.assertTrue(any(c["policies"] == ["rule_based", "llm"] for c in x1["_comparisons"]))

    def test_condition_label(self):
        m = load("analyze_learning")
        self.assertEqual(m.condition_of({"gain_scale": 2.0}), "x2")
        self.assertEqual(m.condition_of({"gain_scale": 1.0, "variant": "high_support_value",
                                         "prompt_variant": "coverage"}), "x1 high_support_value prompt=coverage")


if __name__ == "__main__":
    unittest.main()
