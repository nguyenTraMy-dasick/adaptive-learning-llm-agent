"""Tests cho evaluation/metrics.py và run_decision_evaluation.py (Thành viên 3)."""
import importlib.util
import json
import sys
import unittest

from _helpers import PROJECT_ROOT, question_bank

sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

import metrics  # noqa: E402

from adaptive_learning.policies import RandomPolicy, RuleBasedPolicy  # noqa: E402


def load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_decision_evaluation", PROJECT_ROOT / "evaluation" / "run_decision_evaluation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMetrics(unittest.TestCase):
    def test_label_agreement(self):
        label = {
            "preferred_actions": [{"action_type": "EXPLAIN", "concept": "Lists", "difficulty": None}],
            "acceptable_actions": [{"action_type": "ASK", "concept": "Lists", "difficulty": "Easy"}],
        }
        explain = {"action_type": "EXPLAIN", "concept": "Lists", "difficulty": None}
        ask_easy = {"action_type": "ASK", "concept": "Lists", "difficulty": "Easy"}
        explain_other = {"action_type": "EXPLAIN", "concept": "Strings", "difficulty": None}
        self.assertEqual(metrics.label_agreement(explain, label), {"exact": True, "acceptable": True, "type": True})
        self.assertEqual(metrics.label_agreement(ask_easy, label), {"exact": False, "acceptable": True, "type": False})
        self.assertEqual(metrics.label_agreement(explain_other, label)["type"], True)
        self.assertEqual(metrics.label_agreement(None, label)["acceptable"], False)

    def test_scenario_agreement_averages_annotators(self):
        a = {"action_type": "HINT", "concept": "X", "difficulty": None}
        labels = [{"preferred_actions": [a]}, {"preferred_actions": [{**a, "action_type": "EXPLAIN"}]}, {}]
        self.assertEqual(metrics.scenario_agreement(a, labels)["exact"], 0.5)
        self.assertIsNone(metrics.scenario_agreement(a, []))

    def test_auto_flags(self):
        ctx = {"focus_concept": "Lists", "last_action": {"action_type": "EXPLAIN", "concept": "Lists", "difficulty": None}}
        avail = [{"action_type": "ASK", "concept": "Lists", "difficulty": "Easy"}]
        flags = metrics.auto_flags({"action_type": "ADVANCE", "concept": "Dictionaries"}, {"Lists": 0.3}, ctx, avail)
        self.assertEqual(flags, ["premature_advance"])
        self.assertEqual(metrics.auto_flags({"action_type": "ASK", "concept": "Lists", "difficulty": "Hard"},
                                            {"Lists": 0.2}, ctx, avail), ["too_hard"])
        self.assertEqual(metrics.auto_flags({"action_type": "EXPLAIN", "concept": "Lists", "difficulty": None},
                                            {"Lists": 0.3}, ctx, avail), ["repeated_support"])
        self.assertEqual(metrics.auto_flags(None, {}, ctx, avail), ["no_decision"])

    def test_learning_metrics(self):
        self.assertAlmostEqual(metrics.learning_gain(0.4, 0.7), 0.3)
        self.assertAlmostEqual(metrics.normalized_gain(0.4, 0.7), 0.5)
        self.assertIsNone(metrics.normalized_gain(1.0, 1.0))
        self.assertAlmostEqual(metrics.efficiency(0.3, 10), 0.03)
        self.assertIsNone(metrics.efficiency(0.3, 0))


class TestDecisionEvaluationRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()
        cls.qb = question_bank()
        cls.scenarios = cls.runner.load_scenarios(cls.runner.DEFAULT_SCENARIOS)

    def test_scenarios_are_consistent(self):
        ids = [s["id"] for s in self.scenarios]
        self.assertEqual(len(ids), len(set(ids)))
        for sc in self.scenarios:
            with self.subTest(scenario=sc["id"]):
                for qid in sc["learner_state"]["attempted_question_ids"]:
                    self.assertTrue(self.qb.has_question(qid), qid)
                focus = sc["context"]["focus_concept"]
                if focus:
                    self.assertTrue(self.qb.concept_graph.has_concept(focus))

    def test_all_policies_valid_on_every_scenario(self):
        for policy in (RandomPolicy(seed=0), RuleBasedPolicy(concept_graph=self.qb.concept_graph)):
            records = self.runner.evaluate_policy(policy, self.scenarios, self.qb)
            self.assertEqual(len(records), len(self.scenarios))
            self.assertTrue(all(r["valid"] for r in records), policy.name)
            summary = metrics.summarize_decisions(records)
            self.assertEqual(summary["valid_rate"], 1.0)
            json.dumps(records)  # kết quả phải serialize được

    def test_llm_repeats_consistency_and_comparison(self):
        class FirstAction:
            def __call__(self, messages):
                return '{"action_index": 0, "rationale": "t"}'

        scenarios = json.loads(json.dumps(self.scenarios[:6]))
        for sc in scenarios:  # nhãn giả: action đầu tiên
            from adaptive_learning.action_space import build_available_actions
            from adaptive_learning.policies import DecisionContext
            from adaptive_learning.schemas import LearnerState
            acts = build_available_actions(LearnerState.from_dict(sc["learner_state"]), self.qb,
                                           DecisionContext.from_dict(sc["context"]))
            a = acts[0].to_dict()
            a.pop("rationale")
            sc["expert_labels"] = [{"annotator": "T", "preferred_actions": [a]}]
        records, summaries, comparisons = self.runner.run_evaluation(
            ["random", "rule", "llm"], scenarios, self.qb, random_repeats=3, llm_repeats=2, llm_client=FirstAction())
        self.assertEqual(sum(r["policy"] == "llm" for r in records), 12)
        self.assertEqual(summaries["llm"]["consistency"], 1.0)
        self.assertEqual(summaries["llm"]["exact_agreement"], 1.0)
        self.assertIsNone(summaries["rule_based"]["consistency"])  # chạy một lần
        pairs = {tuple(c["policies"]) for c in comparisons["acceptable"]}
        self.assertIn(("rule_based", "llm"), pairs)

    def test_resume_after_api_failure(self):
        import tempfile
        from pathlib import Path

        class Client:
            def __init__(self, budget, model="m1"):
                self.budget, self.model, self.calls = budget, model, 0

            def __call__(self, messages):
                if self.calls >= self.budget:
                    raise TimeoutError("quota")
                self.calls += 1
                return '{"action_index": 0, "rationale": "t"}'

        scenarios = self.scenarios[:5]  # S01 chỉ có 1 action nên không tốn request
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "x.partial.jsonl"
            with self.assertRaises(self.runner.PolicyUnavailableError):
                self.runner.run_evaluation(["llm"], scenarios, self.qb, llm_repeats=2,
                                           llm_client=Client(5), checkpoint=ckpt)
            done = self.runner.load_checkpoint(ckpt)
            # Lượt 1: S01 (miễn phí) + 4 request; lượt 2: S01 (miễn phí) + S02 (request thứ 5), dừng ở S03
            self.assertEqual(len(done), 7)
            with self.assertRaises(SystemExit):  # đổi model giữa chừng bị chặn
                self.runner.run_evaluation(["llm"], scenarios, self.qb, llm_repeats=2,
                                           llm_client=Client(100, model="m2"), done=done, checkpoint=ckpt)
            client = Client(100)
            records, _, _ = self.runner.run_evaluation(["llm"], scenarios, self.qb, llm_repeats=2,
                                                       llm_client=client, done=done, checkpoint=ckpt)
            self.assertEqual(len(records), 10)
            self.assertEqual(client.calls, 3)  # chỉ gọi cho phần còn thiếu (S03–S05 lượt 2)
            self.assertTrue(all(r["valid"] for r in records))

    def test_agreement_computed_when_labels_exist(self):
        sc = json.loads(json.dumps(self.scenarios[0]))  # S01: chỉ có ADVANCE Variables
        sc["expert_labels"] = [{"annotator": "T", "preferred_actions": [
            {"action_type": "ADVANCE", "concept": "Variables & assignment", "difficulty": None}]}]
        records = self.runner.evaluate_policy(RuleBasedPolicy(), [sc], self.qb)
        self.assertEqual(records[0]["agreement"]["exact"], 1.0)
        self.assertEqual(metrics.summarize_decisions(records)["exact_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
