"""Thành viên 3: công cụ gán nhãn expert cho Phase 5.

Quy trình (xem decision_rubric.md):

1. Xuất phiếu cho từng người gán nhãn (mỗi người một file, gán độc lập):
       python evaluation/annotation.py export --annotator A1
   → evaluation/annotations/A1.csv (mở bằng Excel/Google Sheets) và A1.md (bản dễ đọc).
   Phiếu chỉ chứa đúng thông tin mà policy nhận được (learner state, bối cảnh, danh sách
   action đánh số), KHÔNG có quyết định của bất kỳ policy nào.
2. Người gán điền cột `preferred` (số thứ tự action nên chọn, nhiều số thì cách nhau bởi `;`),
   `acceptable` (tùy chọn) và `notes`.
3. Nhập nhãn vào decision_scenarios.json:
       python evaluation/annotation.py import --annotator A1 evaluation/annotations/A1.csv
4. Xem độ đồng thuận giữa các annotator:
       python evaluation/annotation.py agreement
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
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

from adaptive_learning.action_space import build_available_actions  # noqa: E402
from adaptive_learning.policies.base import DecisionContext  # noqa: E402
from adaptive_learning.policies.llm_policy import build_user_prompt  # noqa: E402
from adaptive_learning.question_bank import QuestionBank  # noqa: E402
from adaptive_learning.schemas import Action, LearnerState  # noqa: E402
from metrics import cohen_kappa  # noqa: E402

SCENARIOS_PATH = PROJECT_ROOT / "evaluation" / "decision_scenarios.json"
ANNOTATION_DIR = PROJECT_ROOT / "evaluation" / "annotations"
CSV_FIELDS = ["scenario_id", "description", "situation", "preferred", "acceptable", "notes"]


def load_data(path: Path = SCENARIOS_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_data(data: dict[str, Any], path: Path = SCENARIOS_PATH) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n")


def scenario_actions(scenario: dict[str, Any], question_bank: QuestionBank) -> tuple[Action, ...]:
    state = LearnerState.from_dict(scenario["learner_state"])
    context = DecisionContext.from_dict(scenario.get("context"))
    return build_available_actions(state, question_bank, context)


def situation_text(scenario: dict[str, Any], question_bank: QuestionBank) -> str:
    """Đúng phần thông tin policy nhận (không có cấu trúc graph để phiếu ngắn gọn)."""
    state = LearnerState.from_dict(scenario["learner_state"])
    context = DecisionContext.from_dict(scenario.get("context"))
    actions = scenario_actions(scenario, question_bank)
    return build_user_prompt(state, actions, context, concept_graph=None)


# ---------------------------------------------------------------- export
def export(annotator: str, out_dir: Path, question_bank: QuestionBank, data: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / f"{annotator}.csv", out_dir / f"{annotator}.md"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:  # BOM để Excel hiển thị đúng tiếng Việt
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for sc in data["scenarios"]:
            writer.writerow({"scenario_id": sc["id"], "description": sc["description"],
                             "situation": situation_text(sc, question_bank),
                             "preferred": "", "acceptable": "", "notes": ""})
    lines = [f"# Phiếu gán nhãn Phase 5 — {annotator}", "",
             "Ghi số thứ tự action vào cột `preferred` (nên chọn) và `acceptable` (chấp nhận được) trong file CSV.",
             "Gán độc lập, không xem quyết định của các policy hay của người khác.",
             "", "Concept theo thứ tự chương trình (tiên quyết trong ngoặc):", ""]
    graph = question_bank.concept_graph
    for concept in graph.topological_sort():
        lines.append(f"- {concept} [{', '.join(graph.get_prerequisites(concept)) or 'none'}]")
    lines.append("")
    for sc in data["scenarios"]:
        lines += [f"## {sc['id']}", "", sc["description"], "", "```text", situation_text(sc, question_bank), "```", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


# ---------------------------------------------------------------- import
def _parse_indices(raw: str, n_actions: int, scenario_id: str, column: str) -> list[int]:
    raw = (raw or "").strip()
    if not raw:
        return []
    parts = [p for p in re.split(r"[;,\s]+", raw) if p]
    indices = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"{scenario_id}: '{column}' phải là số thứ tự action, nhận được {p!r}")
        i = int(p)
        if not 0 <= i < n_actions:
            raise ValueError(f"{scenario_id}: '{column}' = {i} nằm ngoài 0..{n_actions - 1}")
        if i not in indices:
            indices.append(i)
    return indices


def import_labels(annotator: str, csv_path: Path, question_bank: QuestionBank,
                  data: dict[str, Any]) -> dict[str, int]:
    by_id = {sc["id"]: sc for sc in data["scenarios"]}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labeled = skipped = 0
    for row in rows:
        sid = (row.get("scenario_id") or "").strip()
        if sid not in by_id:
            raise ValueError(f"Không có scenario {sid!r} trong {SCENARIOS_PATH.name}")
        sc = by_id[sid]
        actions = scenario_actions(sc, question_bank)
        preferred = _parse_indices(row.get("preferred", ""), len(actions), sid, "preferred")
        acceptable = [i for i in _parse_indices(row.get("acceptable", ""), len(actions), sid, "acceptable")
                      if i not in preferred]
        if not preferred:
            skipped += 1
            continue
        label = {
            "annotator": annotator,
            "preferred_actions": [actions[i].to_dict() for i in preferred],
            "acceptable_actions": [actions[i].to_dict() for i in acceptable],
            "notes": (row.get("notes") or "").strip(),
        }
        for a in label["preferred_actions"] + label["acceptable_actions"]:
            a.pop("rationale", None)
        sc["expert_labels"] = [lab for lab in sc.get("expert_labels", []) if lab.get("annotator") != annotator]
        sc["expert_labels"].append(label)
        labeled += 1
    return {"labeled": labeled, "skipped": skipped}


# ------------------------------------------------------------- agreement
def _primary(label: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    acts = label.get("preferred_actions") or []
    if not acts:
        return None
    a = acts[0]
    return (a.get("action_type"), a.get("concept"), a.get("difficulty"))


def agreement(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Đồng thuận từng cặp annotator trên các scenario cả hai cùng gán."""
    annotators = sorted({lab["annotator"] for sc in data["scenarios"] for lab in sc.get("expert_labels", [])})
    results = []
    for a, b in itertools.combinations(annotators, 2):
        prim_a, prim_b, overlap = [], [], []
        for sc in data["scenarios"]:
            labs = {lab["annotator"]: lab for lab in sc.get("expert_labels", [])}
            if a in labs and b in labs and _primary(labs[a]) and _primary(labs[b]):
                prim_a.append(_primary(labs[a]))
                prim_b.append(_primary(labs[b]))
                set_a = {tuple(x.get(k) for k in ("action_type", "concept", "difficulty"))
                         for x in labs[a]["preferred_actions"]}
                set_b = {tuple(x.get(k) for k in ("action_type", "concept", "difficulty"))
                         for x in labs[b]["preferred_actions"]}
                overlap.append(bool(set_a & set_b))
        n = len(prim_a)
        results.append({
            "pair": (a, b),
            "n": n,
            "percent_agreement": (sum(x == y for x, y in zip(prim_a, prim_b)) / n) if n else None,
            "kappa_action": cohen_kappa(prim_a, prim_b) if n else None,
            "kappa_action_type": cohen_kappa([x[0] for x in prim_a], [y[0] for y in prim_b]) if n else None,
            "preferred_overlap": (sum(overlap) / n) if n else None,
        })
    return results


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gán nhãn expert cho Phase 5.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_exp = sub.add_parser("export", help="Xuất phiếu gán nhãn cho một annotator")
    p_exp.add_argument("--annotator", required=True)
    p_exp.add_argument("--out-dir", type=Path, default=ANNOTATION_DIR)
    p_imp = sub.add_parser("import", help="Nhập nhãn từ CSV đã điền")
    p_imp.add_argument("--annotator", required=True)
    p_imp.add_argument("csv_path", type=Path)
    p_agr = sub.add_parser("agreement", help="Độ đồng thuận giữa các annotator")
    for p in (p_exp, p_imp, p_agr):
        p.add_argument("--scenarios", type=Path, default=SCENARIOS_PATH)
    args = parser.parse_args(argv)

    if args.command == "agreement":
        data = load_data(args.scenarios)
        rows = agreement(data)
        if not rows:
            print("Cần ít nhất 2 annotator đã nhập nhãn.")
            return 0
        print(f"{'cặp':<12}{'n':>4}{'% đồng ý':>10}{'kappa (action)':>16}{'kappa (loại)':>14}{'giao preferred':>16}")
        for r in rows:
            print(f"{r['pair'][0] + '-' + r['pair'][1]:<12}{r['n']:>4}{_fmt(r['percent_agreement']):>10}"
                  f"{_fmt(r['kappa_action']):>16}{_fmt(r['kappa_action_type']):>14}{_fmt(r['preferred_overlap']):>16}")
        return 0

    question_bank = QuestionBank()
    data = load_data(args.scenarios)
    if args.command == "export":
        csv_path, md_path = export(args.annotator, args.out_dir, question_bank, data)
        print(f"Đã xuất: {csv_path}\n         {md_path}")
    else:
        stats = import_labels(args.annotator, args.csv_path, question_bank, data)
        save_data(data, args.scenarios)
        print(f"{args.annotator}: nhập {stats['labeled']} scenario, bỏ qua {stats['skipped']} dòng chưa điền.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
