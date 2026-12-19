"""Phân tích lỗi (failure analysis) cho Phase 5 — KHÔNG gọi API, chỉ đọc kết quả đã lưu.

Trả lời hai câu hỏi trong feedback 2 của mentor:
1. Các scenario mà mọi lần chạy LLM đều không được cả hai annotator chấp nhận có pattern chung không?
2. Vì sao LLM không bao giờ chọn REVIEW_PREREQUISITE?

Cách phân loại lỗi (tự động, có thể kiểm tra lại bằng tay trong file .md sinh ra):
- escalate_difficulty: LLM chọn ASK cùng concept với annotator nhưng khó hơn mọi độ khó annotator chọn.
- skip_prerequisite: cả hai annotator muốn REVIEW_PREREQUISITE, LLM chọn action khác.
- annotator_split: hai annotator chọn action khác loại nhau, LLM trùng với lựa chọn của một người.
- other: các trường hợp còn lại.

Ví dụ:
    python evaluation/analyze_decisions.py
    python evaluation/analyze_decisions.py --results results/decision_eval_final.json --out results/failure_analysis
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "decision_eval_final.json"
DEFAULT_SCENARIOS = PROJECT_ROOT / "evaluation" / "decision_scenarios.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "failure_analysis"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DIFF_RANK = {"Easy": 0, "Medium": 1, "Hard": 2}
CATEGORY_LABELS = {
    "escalate_difficulty": "Tăng độ khó quá nhanh sau một câu đúng",
    "skip_prerequisite": "Bỏ qua tiên quyết yếu (không chọn REVIEW_PREREQUISITE)",
    "annotator_split": "Hai annotator không thống nhất, LLM trùng một người",
    "other": "Khác",
}


def action_str(a: dict[str, Any] | None) -> str:
    if not a:
        return "-"
    return " ".join(x for x in (a.get("action_type"), a.get("concept"), a.get("difficulty")) if x)


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (a.get("action_type"), a.get("concept"), a.get("difficulty")) == (
        b.get("action_type"), b.get("concept"), b.get("difficulty"))


def classify(scenario: dict[str, Any], decision: dict[str, Any]) -> str:
    labels = scenario["expert_labels"]
    preferred = [[a for a in lab["preferred_actions"]] for lab in labels]
    pref_types = [{a["action_type"] for a in p} for p in preferred]

    if all("REVIEW_PREREQUISITE" in t for t in pref_types) and decision["action_type"] != "REVIEW_PREREQUISITE":
        return "skip_prerequisite"
    if len(pref_types) >= 2 and pref_types[0].isdisjoint(pref_types[1]):
        if any(_same(decision, a) for p in preferred for a in p):
            return "annotator_split"
    if decision["action_type"] == "ASK" and decision.get("difficulty") in DIFF_RANK:
        asks = [a for p in preferred for a in p
                if a["action_type"] == "ASK" and a.get("concept") == decision.get("concept")
                and a.get("difficulty") in DIFF_RANK]
        if asks and DIFF_RANK[decision["difficulty"]] > max(DIFF_RANK[a["difficulty"]] for a in asks):
            return "escalate_difficulty"
    return "other"


def _labels_accept(scenario: dict[str, Any], decision: dict[str, Any]) -> list[bool]:
    out = []
    for lab in scenario["expert_labels"]:
        ok = lab["preferred_actions"] + lab["acceptable_actions"]
        out.append(any(_same(decision, a) for a in ok))
    return out


def escalation_stats(records: list[dict[str, Any]], scenarios: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sau một câu ASK trả lời ĐÚNG, policy có chọn câu khó hơn câu vừa làm không? So với annotator."""
    out: dict[str, Any] = {}
    eligible = []
    for sid, s in scenarios.items():
        ctx = s["context"]
        last = ctx.get("last_action") or {}
        if ctx.get("last_correct") is True and last.get("action_type") == "ASK" and last.get("difficulty") in DIFF_RANK:
            eligible.append(sid)

    def harder(decision: dict[str, Any] | None, last_diff: str) -> bool:
        return bool(decision) and decision.get("action_type") == "ASK" and \
            DIFF_RANK.get(decision.get("difficulty"), -1) > DIFF_RANK[last_diff]

    for policy in ("random", "rule_based", "llm"):
        rows = [r for r in records if r["policy"] == policy and r["scenario"] in eligible and r["valid"]]
        if rows:
            n = sum(harder(r["decision"], scenarios[r["scenario"]]["context"]["last_action"]["difficulty"])
                    for r in rows)
            out[policy] = {"rate": n / len(rows), "n_decisions": len(rows)}
    ann = []
    for sid in eligible:
        last_diff = scenarios[sid]["context"]["last_action"]["difficulty"]
        for lab in scenarios[sid]["expert_labels"]:
            for a in lab["preferred_actions"]:
                ann.append(harder(a, last_diff))
    out["annotators_preferred"] = {"rate": sum(ann) / len(ann) if ann else None, "n_decisions": len(ann)}
    out["n_scenarios"] = len(eligible)
    return out


def review_stats(records: list[dict[str, Any]], scenarios: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """REVIEW_PREREQUISITE: annotator muốn khi nào, các policy chọn gì ở những scenario đó."""
    both, either = [], []
    for sid, s in scenarios.items():
        t = [{a["action_type"] for a in lab["preferred_actions"]} for lab in s["expert_labels"]]
        if all("REVIEW_PREREQUISITE" in x for x in t):
            both.append(sid)
        elif any("REVIEW_PREREQUISITE" in x for x in t):
            either.append(sid)
    detail = []
    for sid in both + either:
        row: dict[str, Any] = {"scenario": sid, "both_annotators_prefer_review": sid in both,
                               "description": scenarios[sid]["description"]}
        for policy in ("rule_based", "llm"):
            ds = [r["decision"] for r in records if r["policy"] == policy and r["scenario"] == sid and r["valid"]]
            row[policy] = sorted({action_str(d) for d in ds})
            row[f"{policy}_acceptable"] = [r["agreement"]["acceptable"] for r in records
                                           if r["policy"] == policy and r["scenario"] == sid]
        detail.append(row)
    counts = collections.Counter()
    for r in records:
        if r["policy"] in ("rule_based", "llm") and r["valid"]:
            counts[(r["policy"], r["decision"]["action_type"])] += 1
    totals = collections.Counter(r["policy"] for r in records if r["policy"] in ("rule_based", "llm") and r["valid"])
    dist = {p: {a: counts[(p, a)] / totals[p] for (pp, a) in counts if pp == p} for p in totals}
    return {"scenarios_both_prefer_review": both, "scenarios_one_prefers_review": either,
            "detail": detail, "action_distribution": dist}


def analyze(results: dict[str, Any], scenarios: dict[str, dict[str, Any]]) -> dict[str, Any]:
    records = results["records"]
    llm_by_s: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    rule_by_s: dict[str, dict[str, Any]] = {}
    for r in records:
        if r["policy"] == "llm":
            llm_by_s[r["scenario"]].append(r)
        elif r["policy"] == "rule_based":
            rule_by_s[r["scenario"]] = r

    failures = []
    for sid, rows in sorted(llm_by_s.items()):
        if not rows or max(r["agreement"]["acceptable"] for r in rows) >= 1.0:
            continue
        s = scenarios[sid]
        decisions = [r["decision"] for r in rows if r["valid"] and r["decision"]]
        main = collections.Counter(action_str(d) for d in decisions).most_common(1)[0][0] if decisions else "-"
        main_decision = next(d for d in decisions if action_str(d) == main) if decisions else None
        rule = rule_by_s.get(sid)
        failures.append({
            "scenario": sid,
            "description": s["description"],
            "focus": s["context"].get("focus_concept"),
            "mastery": {k: round(v, 2) for k, v in s["learner_state"]["mastery"].items()},
            "last_action": action_str(s["context"].get("last_action")),
            "last_correct": s["context"].get("last_correct"),
            "annotators": [{"annotator": lab["annotator"],
                            "preferred": [action_str(a) for a in lab["preferred_actions"]],
                            "acceptable": [action_str(a) for a in lab["acceptable_actions"]],
                            "notes": lab.get("notes", "")} for lab in s["expert_labels"]],
            "llm_action": main,
            "llm_consistent": len({action_str(d) for d in decisions}) == 1,
            "llm_acceptable": [r["agreement"]["acceptable"] for r in rows],
            "llm_rejected_by_both": all(r["agreement"]["acceptable"] == 0 for r in rows),
            "llm_rationale": rows[0]["decision"].get("rationale", "") if rows[0].get("decision") else "",
            "rule_action": action_str(rule["decision"]) if rule else "-",
            "rule_acceptable": rule["agreement"]["acceptable"] if rule else None,
            "same_as_rule": bool(rule and main_decision and _same(rule["decision"], main_decision)),
            "category": classify(s, main_decision) if main_decision else "other",
        })
    cat = collections.Counter(f["category"] for f in failures)
    return {
        "criterion": "mọi lần chạy LLM có acceptable < 1 (không được cả hai annotator chấp nhận)",
        "n_failures": len(failures),
        "categories": {k: {"label": CATEGORY_LABELS[k], "count": v,
                           "scenarios": [f["scenario"] for f in failures if f["category"] == k]}
                       for k, v in cat.most_common()},
        "n_rejected_by_both": sum(f["llm_rejected_by_both"] for f in failures),
        "n_same_as_rule": sum(f["same_as_rule"] for f in failures),
        "failures": failures,
        "difficulty_escalation_after_correct": escalation_stats(records, scenarios),
        "review_prerequisite": review_stats(records, scenarios),
    }


def to_markdown(a: dict[str, Any]) -> str:
    L = ["# Phân tích lỗi Phase 5 (sinh tự động bởi evaluation/analyze_decisions.py)", "",
         f"Tiêu chí: {a['criterion']}. Số scenario: **{a['n_failures']}**; trong đó "
         f"{a['n_rejected_by_both']} scenario cả hai annotator đều không chấp nhận; "
         f"{a['n_same_as_rule']} scenario LLM chọn giống hệt rule-based.", "", "## Phân loại", "",
         "| Nhóm lỗi | Số scenario | Scenario |", "|---|---|---|"]
    for k, v in a["categories"].items():
        L.append(f"| {v['label']} | {v['count']} | {', '.join(v['scenarios'])} |")
    e = a["difficulty_escalation_after_correct"]
    L += ["", "## Tăng độ khó sau một câu trả lời đúng", "",
          f"Trên {e['n_scenarios']} scenario mà câu ASK gần nhất được trả lời đúng: tỉ lệ chọn câu khó hơn câu vừa làm.", "",
          "| Ai | Tỉ lệ | Số quyết định |", "|---|---|---|"]
    for k in ("annotators_preferred", "rule_based", "llm", "random"):
        if k in e and e[k]["rate"] is not None:
            L.append(f"| {k} | {e[k]['rate']:.0%} | {e[k]['n_decisions']} |")
    r = a["review_prerequisite"]
    L += ["", "## REVIEW_PREREQUISITE", "",
          f"Cả hai annotator chọn REVIEW_PREREQUISITE ở: {', '.join(r['scenarios_both_prefer_review']) or '-'}; "
          f"một annotator: {', '.join(r['scenarios_one_prefers_review']) or '-'}.", "",
          "| Scenario | Cả hai muốn REVIEW? | Rule-based | LLM | LLM acceptable |", "|---|---|---|---|---|"]
    for d in r["detail"]:
        L.append(f"| {d['scenario']} | {'có' if d['both_annotators_prefer_review'] else 'một người'} | "
                 f"{'; '.join(d['rule_based'])} | {'; '.join(d['llm'])} | {d['llm_acceptable']} |")
    L += ["", "## Chi tiết từng scenario", ""]
    for f in a["failures"]:
        L += [f"### {f['scenario']} — {CATEGORY_LABELS[f['category']]}", "",
              f"- Tình huống: {f['description']}",
              f"- Focus: {f['focus']}; mastery: {f['mastery']}",
              f"- Action trước: {f['last_action']} → {'đúng' if f['last_correct'] else 'sai' if f['last_correct'] is False else '-'}"]
        for an in f["annotators"]:
            L.append(f"- {an['annotator']}: ưu tiên {an['preferred']}, chấp nhận {an['acceptable']} — {an['notes']}")
        L += [f"- LLM (3 lần{' giống nhau' if f['llm_consistent'] else ''}): **{f['llm_action']}**, acceptable = {f['llm_acceptable']}",
              f"- Lý do LLM: \"{f['llm_rationale']}\"",
              f"- Rule-based: {f['rule_action']} (acceptable = {f['rule_acceptable']})", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phân tích lỗi Phase 5 (không gọi API).")
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Tiền tố file ra: <out>.json và <out>.md")
    args = p.parse_args(argv)
    with open(args.results, encoding="utf-8") as f:
        results = json.load(f)
    with open(args.scenarios, encoding="utf-8") as f:
        scenarios = {s["id"]: s for s in json.load(f)["scenarios"]}
    a = analyze(results, scenarios)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(a, f, ensure_ascii=False, indent=2)
    with open(args.out.with_suffix(".md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(a))
    print(f"{a['n_failures']} scenario lỗi ổn định:")
    for k, v in a["categories"].items():
        print(f"  {v['label']}: {v['count']} ({', '.join(v['scenarios'])})")
    e = a["difficulty_escalation_after_correct"]
    print("Tỉ lệ chọn câu khó hơn sau câu đúng: " + ", ".join(
        f"{k}={e[k]['rate']:.0%}" for k in ("annotators_preferred", "rule_based", "llm") if k in e and e[k]["rate"] is not None))
    print(f"Ghi: {args.out.with_suffix('.json').name}, {args.out.with_suffix('.md').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
