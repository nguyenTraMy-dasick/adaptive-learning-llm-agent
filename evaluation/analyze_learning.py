"""Phân tích cơ chế cho Phase 6 — KHÔNG gọi API, chỉ đọc kết quả đã lưu.

Mục tiêu: kiểm tra bằng số liệu giải thích "LLM học sâu vài concept đầu nhưng không phủ đủ curriculum".
Với mỗi phiên, dùng kiến thức ban đầu (từ hồ sơ learner) và `final_knowledge` (đã lưu trong kết quả):
- touched: số concept có kiến thức thật tăng trong phiên (được dạy / được hỏi ít nhất một lần).
- depth: mức tăng kiến thức trung bình trên các concept touched.
- gain_touched / gain_untouched: phần gain (điểm kỳ vọng trên toàn bộ question bank) đến từ
  các concept touched và untouched (untouched vẫn có thể đổi nhẹ do tiên quyết thay đổi).
- concepts_ge_0_6: số concept có kiến thức thật ≥ 0.6 cuối phiên.
- action_share: tỉ lệ từng loại action.

Ví dụ:
    python evaluation/analyze_learning.py
    python evaluation/analyze_learning.py --results results/learning_experiment_final.json results/learning_experiment_llm_sensitivity.json
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from adaptive_learning.question_bank import QuestionBank  # noqa: E402
from metrics import wilcoxon_signed_rank  # noqa: E402
from simulated_learner import SimulatedLearner, load_profiles  # noqa: E402

DEFAULT_RESULTS = [PROJECT_ROOT / "results" / "learning_experiment_final.json"]
DEFAULT_OUT = PROJECT_ROOT / "results" / "learning_mechanism"
EPS = 1e-9
ACTIONS = ("ASK", "HINT", "EXPLAIN", "REVIEW_PREREQUISITE", "ADVANCE")


def condition_of(r: dict[str, Any]) -> str:
    """Nhãn điều kiện thí nghiệm của một phiên: hệ số học, biến thể learner, biến thể prompt."""
    parts = [f"x{float(r.get('gain_scale', 1.0)):g}"]
    if r.get("variant", "base") != "base":
        parts.append(r["variant"])
    if r.get("prompt_variant", "base") not in ("base", None):
        parts.append(f"prompt={r['prompt_variant']}")
    return " ".join(parts)


def session_metrics(r: dict[str, Any], learner: SimulatedLearner) -> dict[str, Any]:
    initial = dict(learner.knowledge)
    final = r["final_knowledge"]
    n_total = len(learner.question_bank.get_all_questions())
    pre_scores = learner.concept_scores()
    learner.knowledge = dict(final)
    post_scores = learner.concept_scores()
    learner.knowledge = initial
    n_q = {c: len(learner.question_bank.get_questions(concept=c)) for c in pre_scores}
    touched = [c for c in initial if final.get(c, 0.0) > initial[c] + EPS]
    contrib = {c: (post_scores[c] - pre_scores[c]) * n_q[c] / n_total for c in pre_scores}
    total_actions = sum(r.get("action_counts", {}).values()) or 1
    return {
        "touched": len(touched),
        "depth": statistics.fmean(final[c] - initial[c] for c in touched) if touched else 0.0,
        "gain_touched": sum(contrib[c] for c in touched if c in contrib),
        "gain_untouched": sum(v for c, v in contrib.items() if c not in touched),
        "concepts_ge_0_6": sum(final.get(c, 0.0) >= 0.6 for c in initial),
        "action_share": {a: r.get("action_counts", {}).get(a, 0) / total_actions for a in ACTIONS},
    }


def analyze(sessions: list[dict[str, Any]], profiles: dict[str, Any], qb: QuestionBank) -> dict[str, Any]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in sessions:
        if "final_knowledge" not in r or r["learner"] not in profiles:
            continue
        learner = SimulatedLearner(profiles[r["learner"]], qb, seed=0)
        m = session_metrics(r, learner)
        m["gain"] = r["gain"]
        m["key"] = (r["learner"], r["seed"])
        groups[condition_of(r)][r["policy"]].append(m)

    def mean(rows: list[dict[str, Any]], key: str) -> float:
        return statistics.fmean(x[key] for x in rows)

    out: dict[str, Any] = {}
    for cond, by_policy in groups.items():
        out[cond] = {}
        for policy, rows in by_policy.items():
            out[cond][policy] = {
                "n": len(rows),
                "gain": mean(rows, "gain"),
                "touched": mean(rows, "touched"),
                "depth": mean(rows, "depth"),
                "gain_touched": mean(rows, "gain_touched"),
                "gain_untouched": mean(rows, "gain_untouched"),
                "concepts_ge_0_6": mean(rows, "concepts_ge_0_6"),
                "action_share": {a: statistics.fmean(x["action_share"][a] for x in rows) for a in ACTIONS},
            }
        comps = []
        names = list(by_policy)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ga = {x["key"]: x["gain"] for x in by_policy[a]}
                gb = {x["key"]: x["gain"] for x in by_policy[b]}
                keys = sorted(set(ga) & set(gb))
                if len(keys) >= 2:
                    t = wilcoxon_signed_rank([ga[k] for k in keys], [gb[k] for k in keys])
                    comps.append({"policies": [a, b], "n_pairs": len(keys), "mean_diff": t["mean_diff"],
                                  "a_better": t["x_better"], "b_better": t["y_better"], "p_value": t["p_value"]})
        out[cond]["_comparisons"] = comps
    return out


def to_markdown(a: dict[str, Any], n_concepts: int) -> str:
    L = ["# Phân tích cơ chế Phase 6 (sinh tự động bởi evaluation/analyze_learning.py)", "",
         f"Curriculum có {n_concepts} concept. Kết quả trên learner mô phỏng.", ""]
    for cond, by_policy in a.items():
        L += [f"## Điều kiện {cond}", "",
              "| Policy | n | Gain | Concept được dạy | Độ sâu (Δk TB) | Gain từ concept được dạy | Concept k≥0.6 | ASK | HINT | EXPLAIN | REVIEW | ADVANCE |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p, s in by_policy.items():
            if p.startswith("_"):
                continue
            sh = s["action_share"]
            L.append(f"| {p} | {s['n']} | {s['gain']:.3f} | {s['touched']:.1f} | {s['depth']:.3f} | "
                     f"{s['gain_touched']:.3f} | {s['concepts_ge_0_6']:.1f} | {sh['ASK']:.0%} | {sh['HINT']:.0%} | "
                     f"{sh['EXPLAIN']:.0%} | {sh['REVIEW_PREREQUISITE']:.0%} | {sh['ADVANCE']:.0%} |")
        comps = by_policy.get("_comparisons", [])
        if comps:
            L += ["", "Wilcoxon ghép cặp theo (learner, seed) trên gain:", ""]
            for c in comps:
                a, b = c["policies"]
                L.append(f"- {a} vs {b}: n={c['n_pairs']}, chênh lệch TB={c['mean_diff']:+.4f} "
                         f"({a} cao hơn {c['a_better']}, {b} cao hơn {c['b_better']}), p={c['p_value']:.2g}")
        L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phân tích cơ chế Phase 6 (không gọi API).")
    p.add_argument("--results", type=Path, nargs="+", default=DEFAULT_RESULTS)
    p.add_argument("--learners", type=Path, default=PROJECT_ROOT / "data" / "simulated_learners.json")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Tiền tố file ra: <out>.json và <out>.md")
    args = p.parse_args(argv)

    qb = QuestionBank()
    profiles = {pr.id: pr for pr in load_profiles(args.learners, qb.concept_graph)}
    sessions: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            for r in json.load(f)["sessions"]:
                key = (r["policy"], r["learner"], r["seed"], condition_of(r))
                if key not in seen:  # cùng phiên xuất hiện ở nhiều file (do --reuse) chỉ tính một lần
                    seen.add(key)
                    sessions.append(r)
    a = analyze(sessions, profiles, qb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(a, f, ensure_ascii=False, indent=2)
    md = to_markdown(a, len(qb.get_all_concepts()))
    with open(args.out.with_suffix(".md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
