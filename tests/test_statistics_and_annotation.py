"""Tests cho kiểm định thống kê, kappa, công cụ gán nhãn và bộ scenario (Thành viên 3)."""
import contextlib
import importlib.util
import io
import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from _helpers import PROJECT_ROOT, question_bank

import sys
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

import metrics  # noqa: E402

from adaptive_learning.schemas import LearnerState  # noqa: E402
from adaptive_learning.student_model import StudentModel  # noqa: E402


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "evaluation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def brute_force_p(x, y):
    """p-value hai phía bằng cách liệt kê mọi tổ hợp dấu (dùng để đối chiếu)."""
    res = metrics.wilcoxon_signed_rank(x, y)
    diffs = [round(a - b, 9) for a, b in zip(x, y) if abs(a - b) > 1e-12]  # làm tròn: 0.7 - 0.3 == 0.4
    abs_sorted = sorted(abs(d) for d in diffs)
    ranks = {}
    for v in set(abs_sorted):
        idx = [i + 1 for i, a in enumerate(abs_sorted) if a == v]
        ranks[v] = sum(idx) / len(idx)
    r = [ranks[abs(d)] for d in diffs]
    w_obs = res["w_plus"]
    sums = [sum(ri for ri, s in zip(r, signs) if s) for signs in itertools.product([0, 1], repeat=len(r))]
    low = sum(s <= w_obs + 1e-9 for s in sums) / len(sums)
    high = sum(s >= w_obs - 1e-9 for s in sums) / len(sums)
    return min(1.0, 2 * min(low, high))


class TestWilcoxon(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(metrics.wilcoxon_signed_rank([1, 2, 3, 4, 5], [0] * 5)["p_value"], 0.0625)
        x = [0.3, 0.1, 0.5, 0.2, 0.4, 0.6, 0.25]
        y = [0.1, 0.2, 0.2, 0.0, 0.1, 0.3, 0.05]
        self.assertAlmostEqual(metrics.wilcoxon_signed_rank(x, y)["p_value"], 0.03125)  # khớp scipy exact

    def test_matches_brute_force_with_ties_and_zeros(self):
        cases = [
            ([1, 2, 2, 3, 0, 5, 1], [0, 0, 3, 1, 0, 2, 2]),
            ([0.5, 0.5, 0.2, 0.1, 0.9, 0.3, 0.3, 0.7], [0.1, 0.9, 0.2, 0.5, 0.1, 0.7, 0.1, 0.3]),
            ([3, 3, 3, 1, 2, 2, 5, 4, 1, 0], [1, 1, 1, 1, 0, 4, 1, 1, 3, 2]),
        ]
        for x, y in cases:
            with self.subTest(x=x):
                self.assertAlmostEqual(metrics.wilcoxon_signed_rank(x, y)["p_value"], brute_force_p(x, y))

    def test_no_difference_and_effect_sign(self):
        same = metrics.wilcoxon_signed_rank([1, 2, 3], [1, 2, 3])
        self.assertEqual((same["p_value"], same["n_nonzero"]), (1.0, 0))
        res = metrics.wilcoxon_signed_rank([2, 3, 4, 5], [1, 1, 1, 1])
        self.assertEqual(res["effect_size"], 1.0)
        self.assertEqual((res["x_better"], res["y_better"]), (4, 0))

    def test_normal_approximation_for_large_n(self):
        x = [i % 7 + 0.5 for i in range(500)]
        y = [i % 5 for i in range(500)]
        res = metrics.wilcoxon_signed_rank(x, y)
        self.assertEqual(res["method"], "normal")
        self.assertLess(res["p_value"], 1e-6)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            metrics.wilcoxon_signed_rank([1, 2], [1])


class TestKappaAndConsistency(unittest.TestCase):
    def test_cohen_kappa(self):
        self.assertEqual(metrics.cohen_kappa(list("aabb"), list("aabb")), 1.0)
        # Ví dụ chuẩn: po = 0.7, pe = 0.5 → kappa = 0.4
        a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
        b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
        self.assertAlmostEqual(metrics.cohen_kappa(a, b), 0.4)
        self.assertIsNone(metrics.cohen_kappa(["x", "x"], ["x", "x"]))  # không xác định
        self.assertIsNone(metrics.cohen_kappa([], []))

    def test_decision_consistency(self):
        d1 = {"action_type": "ASK", "concept": "Lists", "difficulty": "Easy"}
        d2 = {"action_type": "EXPLAIN", "concept": "Lists", "difficulty": None}
        self.assertEqual(metrics.decision_consistency([d1, d1, d2, d1]), 0.75)
        self.assertIsNone(metrics.decision_consistency([]))


class TestScenarioBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = load_module("build_scenarios")
        cls.qb = question_bank()

    def test_file_matches_builder_output(self):
        """decision_scenarios.json phải đúng là kết quả của build_scenarios.py (không sửa tay)."""
        with open(PROJECT_ROOT / "evaluation" / "decision_scenarios.json", encoding="utf-8") as f:
            stored = {s["id"]: s for s in json.load(f)["scenarios"]}
        built = self.builder.build(self.qb)
        self.assertEqual(len(built["scenarios"]), 40)
        for sc in built["scenarios"]:
            with self.subTest(scenario=sc["id"]):
                self.assertEqual(stored[sc["id"]]["learner_state"], sc["learner_state"])
                self.assertEqual(stored[sc["id"]]["context"], sc["context"])
                self.assertEqual(stored[sc["id"]]["description"], sc["description"])

    def test_mastery_consistent_with_student_model(self):
        """Mastery trong scenario tính lại được từ lịch sử bằng StudentModel."""
        built = self.builder.build(self.qb)
        model = StudentModel()
        for sc in built["scenarios"]:
            state = LearnerState.from_dict(sc["learner_state"])
            for concept, value in state.mastery.items():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertLessEqual(len(state.recent_actions), model.history_limit)

    def test_invalid_history_rejected(self):
        with self.assertRaises(ValueError):
            self.builder.replay(self.builder.adv("Recursion"), self.qb)  # chưa mở tiên quyết

    def test_existing_labels_are_kept(self):
        labels = [{"annotator": "A1", "preferred_actions": [{"action_type": "ADVANCE",
                   "concept": "Variables & assignment", "difficulty": None}], "acceptable_actions": []}]
        built = self.builder.build(self.qb, {"S01": {"description": "Phiên vừa bắt đầu, chưa có dữ liệu nào về learner.",
                                                     "expert_labels": labels}})
        self.assertEqual(built["scenarios"][0]["expert_labels"], labels)


class TestAnnotationTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load_module("annotation")
        cls.qb = question_bank()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.scenarios = self.tmp / "scenarios.json"
        data = json.loads((PROJECT_ROOT / "evaluation" / "decision_scenarios.json").read_text(encoding="utf-8"))
        for sc in data["scenarios"]:  # bản sao không nhãn, độc lập với nhãn thật của nhóm
            sc["expert_labels"] = []
        self.scenarios.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.tool.main(list(args))
        return out.getvalue()

    def fill(self, name, choose):
        import csv
        src = self.tmp / f"{name}.csv"
        with open(src, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            row["preferred"] = choose(i)
        with open(src, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return src

    def test_export_contains_situation_without_policy_output(self):
        self.run_tool("export", "--annotator", "A1", "--out-dir", str(self.tmp), "--scenarios", str(self.scenarios))
        md = (self.tmp / "A1.md").read_text(encoding="utf-8")
        self.assertIn("## S40", md)
        self.assertIn("Available actions", md)
        for leaked in ("rationale", "R5:", "rule_based", "random choice"):
            self.assertNotIn(leaked, md)

    def test_roundtrip_and_agreement(self):
        for name in ("A1", "A2"):
            self.run_tool("export", "--annotator", name, "--out-dir", str(self.tmp), "--scenarios", str(self.scenarios))
        a1 = self.fill("A1", lambda i: "0")
        a2 = self.fill("A2", lambda i: "0" if i % 2 == 0 else "")
        self.run_tool("import", "--annotator", "A1", str(a1), "--scenarios", str(self.scenarios))
        out = self.run_tool("import", "--annotator", "A2", str(a2), "--scenarios", str(self.scenarios))
        self.assertIn("bỏ qua 20", out)
        self.run_tool("import", "--annotator", "A1", str(a1), "--scenarios", str(self.scenarios))  # nhập lại
        data = json.loads(self.scenarios.read_text(encoding="utf-8"))
        self.assertEqual([lab["annotator"] for lab in data["scenarios"][0]["expert_labels"]], ["A2", "A1"])
        self.assertEqual(len(data["scenarios"][1]["expert_labels"]), 1)  # A2 bỏ trống S02
        rows = self.tool.agreement(data)
        self.assertEqual(rows[0]["n"], 20)
        self.assertEqual(rows[0]["percent_agreement"], 1.0)

    def test_invalid_index_rejected(self):
        self.run_tool("export", "--annotator", "A1", "--out-dir", str(self.tmp), "--scenarios", str(self.scenarios))
        bad = self.fill("A1", lambda i: "99")
        with self.assertRaises(ValueError):
            self.tool.import_labels("A1", bad, self.qb, self.tool.load_data(self.scenarios))


if __name__ == "__main__":
    unittest.main()
