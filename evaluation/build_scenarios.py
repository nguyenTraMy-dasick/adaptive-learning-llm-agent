"""Thành viên 3: dựng evaluation/decision_scenarios.json cho Phase 5.

Mỗi scenario được mô tả bằng một LỊCH SỬ HỌC (chuỗi action và kết quả đúng/sai), rồi được
phát lại qua LearningEngine + ActionExecutor + StudentModel thật. Nhờ vậy:
- mastery, recent_actions, recent_errors, attempted_question_ids khớp đúng với hệ thống thật;
- mọi action trong lịch sử đều nằm trong available_actions ở bước đó (engine kiểm tra);
- câu hỏi được chọn đúng như executor chọn (câu chưa làm đầu tiên ở độ khó đó).

Chạy lại script sẽ giữ nguyên expert_labels đã có (theo id scenario).

    python evaluation/build_scenarios.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_learning.action_executor import ActionExecutor  # noqa: E402
from adaptive_learning.engine import LearningEngine  # noqa: E402
from adaptive_learning.policies.base import BasePolicy  # noqa: E402
from adaptive_learning.question_bank import QuestionBank  # noqa: E402
from adaptive_learning.schemas import ActionType, LearnerState, PolicyDecision  # noqa: E402
from adaptive_learning.student_model import StudentModel  # noqa: E402

OUT_PATH = PROJECT_ROOT / "evaluation" / "decision_scenarios.json"

V, DT, EX, ST, BO, CO, WH, FO = ("Variables & assignment", "Data types", "Expressions & operators", "Strings",
                                 "Boolean expressions", "Conditionals", "While loops", "For loops & range")
LI, DI, TU, FU, SC, RE = "Lists", "Dictionaries", "Tuples & unpacking", "Functions", "Scope", "Recursion"

_DIFF = {"E": "Easy", "M": "Medium", "H": "Hard"}


# ------------------------------------------------------------------ DSL lịch sử
def adv(concept: str) -> list[tuple]:
    return [("ADVANCE", concept)]


def rev(concept: str) -> list[tuple]:
    return [("REVIEW_PREREQUISITE", concept)]


def explain() -> list[tuple]:
    return [("EXPLAIN",)]


def hint() -> list[tuple]:
    return [("HINT",)]


def asks(pattern: str) -> list[tuple]:
    """'E1 E0 M1' = Easy đúng, Easy sai, Medium đúng (trên concept đang học)."""
    return [("ASK", _DIFF[tok[0]], tok[1] == "1") for tok in pattern.split()]


def learn(concept: str, pattern: str = "E1 E1 M1 M1") -> list[tuple]:
    """ADVANCE tới concept rồi làm các câu theo pattern (mặc định: 4 câu đúng, mastery 0.87)."""
    return adv(concept) + asks(pattern)


BASICS = learn(V) + learn(DT) + learn(EX)


class _ScriptedPolicy(BasePolicy):
    name = "scripted"

    def __init__(self, events: list[tuple]) -> None:
        self.events = list(events)
        self.current: tuple | None = None

    def select_action(self, learner_state, available_actions, context=None):
        self.current = self.events.pop(0)
        kind = self.current[0]
        focus = context.focus_concept if context else None
        if kind == "ASK":
            return PolicyDecision(ActionType.ASK, focus, self.current[1])
        if kind in ("EXPLAIN", "HINT"):
            return PolicyDecision(ActionType(kind), focus)
        return PolicyDecision(ActionType(kind), self.current[1])

    def respond(self, question) -> str:
        correct = self.current[2]
        if correct:
            return question.correct_answer
        return next(letter for letter in "ABCD" if letter != question.correct_answer)


def replay(events: list[tuple], question_bank: QuestionBank) -> tuple[LearnerState, Any]:
    policy = _ScriptedPolicy(events)
    engine = LearningEngine(policy, question_bank, ActionExecutor(question_bank, StudentModel()))
    state = LearnerState()
    while policy.events:
        result = engine.run_turn(state, policy.respond)
        if not result.valid:
            raise ValueError(f"Invalid history step {policy.current}: {result.error}")
        state = result.updated_state
    return state, engine.context


# ------------------------------------------------------------------ scenarios
# Mô tả chỉ kể lại TÌNH HUỐNG, không gợi ý action nên chọn (để không định hướng người gán nhãn).
SCENARIOS: list[tuple[str, str, list[tuple]]] = [
    ("S01", "Phiên vừa bắt đầu, chưa có dữ liệu nào về learner.", []),
    ("S02", "Đã vững Variables, Data types, Expressions; vừa chuyển sang Functions, chưa làm câu nào.",
     BASICS + adv(FU)),
    ("S03", "Đang học Recursion: đúng câu Easy, vừa sai câu Medium. Functions còn yếu, Scope và Conditionals vững.",
     BASICS + learn(BO) + learn(CO) + learn(FU, "E1 M0 E1") + learn(SC) + learn(RE, "E1 M0")),
    ("S04", "Mới vào Lists, sai ngay câu Easy đầu tiên; các tiên quyết đều vững.",
     BASICS + learn(ST) + learn(FO) + learn(LI, "E0")),
    ("S05", "Strings: đúng 2 câu Easy và 1 câu Medium, vừa sai câu Medium thứ hai.",
     BASICS + learn(ST, "E1 E1 M1 M0")),
    ("S06", "Conditionals: đúng cả 3 câu đã làm (2 Easy, 1 Medium).",
     BASICS + learn(BO) + learn(CO, "E1 E1 M1")),
    ("S07", "Boolean expressions: đúng 4 câu liên tiếp, câu cuối là câu Hard.",
     BASICS + learn(BO, "E1 E1 M1 H1")),
    ("S08", "Scope: sai câu đầu, đúng câu thứ hai, rồi lại sai một câu cùng chủ đề local/global.",
     BASICS + learn(FU) + learn(SC, "E0 E1 M0")),
    ("S09", "While loops: đã làm hết 5 câu, đúng 3 sai 2, câu cuối (Hard) sai.",
     BASICS + learn(BO) + learn(WH, "E1 E0 M1 M1 H0")),
    ("S10", "Dictionaries: sai câu Easy đầu tiên; bước ngay trước là EXPLAIN Dictionaries.",
     BASICS + learn(ST) + learn(FO) + learn(LI) + learn(DI, "E0") + explain()),
    ("S11", "For loops: sai câu Easy đầu, sau đó đúng 2 câu liên tiếp.",
     BASICS + learn(ST) + learn(FO, "E0 E1 M1")),
    ("S12", "Recursion sai 2 câu nên quay lại ôn Functions; sau 3 câu đúng, Functions đã khá vững.",
     BASICS + learn(BO) + learn(CO) + learn(FU, "E1 M0") + learn(SC) + learn(RE, "E0 E0")
     + rev(FU) + asks("E1 M1 H1")),
    ("S13", "Mới vào Data types, sai câu Easy đầu tiên; Variables đã vững.",
     learn(V) + learn(DT, "E0")),
    ("S14", "Mới vào Data types, sai câu Easy đầu tiên; Variables cũng mới đúng 1/2 câu.",
     learn(V, "E1 M0") + learn(DT, "E0")),
    ("S15", "Expressions: đúng và sai xen kẽ qua 4 câu (đúng, sai, đúng, sai).",
     learn(V) + learn(DT) + learn(EX, "E1 M0 E1 M0")),
    ("S16", "Strings: sai câu Medium, nhận HINT, rồi sai tiếp câu Medium kế tiếp.",
     BASICS + learn(ST, "E1 M0") + hint() + asks("M0")),
    ("S17", "Strings: sai câu Medium, nhận HINT, rồi đúng câu Medium kế tiếp.",
     BASICS + learn(ST, "E1 M0") + hint() + asks("M1")),
    ("S18", "Lists: đúng 4 câu liên tiếp, chỉ còn câu Hard chưa làm.",
     BASICS + learn(ST) + learn(FO) + learn(LI)),
    ("S19", "Chuyển sang Tuples khi Lists mới đúng 3/3 câu; sai câu Easy đầu tiên của Tuples.",
     BASICS + learn(ST) + learn(FO) + learn(LI, "E1 E1 M1") + learn(TU, "E0")),
    ("S20", "Dictionaries: đúng câu Easy, sai câu Medium; Lists còn chưa vững (đúng 3, sai 1).",
     BASICS + learn(ST) + learn(FO) + learn(LI, "E1 E1 M1 M0") + learn(DI, "E1 M0")),
    ("S21", "While loops: đúng 4 câu liên tiếp, chỉ còn câu Hard.",
     BASICS + learn(BO) + learn(WH)),
    ("S22", "Mới vào While loops, sai câu Easy đầu; Boolean expressions mới đúng 1/2 câu.",
     BASICS + learn(BO, "E1 M0") + learn(WH, "E0")),
    ("S23", "Conditionals: sai cả 2 câu Easy, đã hết câu Easy.",
     BASICS + learn(BO) + learn(CO, "E0 E0")),
    ("S24", "Conditionals: sai câu Easy, được EXPLAIN, rồi sai tiếp câu Easy còn lại.",
     BASICS + learn(BO) + learn(CO, "E0") + explain() + asks("E0")),
    ("S25", "Functions: đúng câu Easy đầu, sau đó sai liên tiếp 2 câu, cả hai đều về giá trị trả về (return).",
     BASICS + learn(FU, "E1 E0 M0")),
    ("S26", "Functions: đúng 1 câu Easy và 1 câu Medium.",
     BASICS + learn(FU, "E1 M1")),
    ("S27", "Mới vào Scope khi Functions mới đúng 1/2 câu; sai câu Easy đầu của Scope.",
     BASICS + learn(FU, "E1 M0") + learn(SC, "E0")),
    ("S28", "Mọi tiên quyết của Recursion đã vững; vừa chuyển sang Recursion, chưa làm câu nào.",
     BASICS + learn(BO) + learn(CO) + learn(FU) + learn(SC) + adv(RE)),
    ("S29", "Recursion: đúng 1 câu Easy và 1 câu Medium.",
     BASICS + learn(BO) + learn(CO) + learn(FU) + learn(SC) + learn(RE, "E1 M1")),
    ("S30", "Recursion: đúng 3 câu (Easy, Easy, Medium), vừa sai câu Hard.",
     BASICS + learn(BO) + learn(CO) + learn(FU) + learn(SC) + learn(RE, "E1 E1 M1 H0")),
    ("S31", "Recursion: đã làm hết 5 câu, chỉ đúng 2; câu cuối sai.",
     BASICS + learn(BO) + learn(CO) + learn(FU) + learn(SC) + learn(RE, "E1 E0 M1 M0 H0")),
    ("S32", "Phiên dài: đã vững hầu hết concept trước đó; Dictionaries vừa đúng 4 câu liên tiếp.",
     BASICS + learn(ST) + learn(FO) + learn(LI) + learn(BO) + learn(CO) + learn(DI)),
    ("S33", "Dictionaries: đúng 2 câu Easy.",
     BASICS + learn(ST) + learn(FO) + learn(LI) + learn(DI, "E1 E1")),
    ("S34", "Tuples: đúng 2 câu Easy, vừa sai câu Medium; Lists đã vững.",
     BASICS + learn(ST) + learn(FO) + learn(LI) + learn(TU, "E1 E1 M0")),
    ("S35", "For loops: sai cả 2 câu Easy, cả hai đều là lỗi về cách range sinh giá trị.",
     BASICS + learn(ST) + learn(FO, "E0 E0")),
    ("S36", "Expressions sai 2 câu nên quay lại ôn Data types; vừa đúng câu Hard còn lại của Data types.",
     learn(V) + learn(DT, "E1 E1 M1 M0") + learn(EX, "E0 M0") + rev(DT) + asks("H1")),
    ("S37", "Boolean expressions: đúng, sai, rồi đúng (Easy, Easy, Medium).",
     BASICS + learn(BO, "E1 E0 M1")),
    ("S38", "Variables: đúng 3 câu liên tiếp, vừa sai câu Hard.",
     learn(V, "E1 E1 M1 H0")),
    ("S39", "Chuyển sang Strings khi Expressions mới làm 1 câu (đúng); vừa đúng câu Easy đầu của Strings.",
     learn(V) + learn(DT) + learn(EX, "E1") + learn(ST, "E1")),
    ("S40", "Scope: sai câu Easy, nhận HINT, rồi đúng câu Easy kế tiếp.",
     BASICS + learn(FU) + learn(SC, "E0") + hint() + asks("E1")),
]


def build(question_bank: QuestionBank, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    existing = existing or {}
    scenarios = []
    for sid, description, events in SCENARIOS:
        state, context = replay(events, question_bank)
        old = existing.get(sid, {})
        if old and old.get("expert_labels") and old.get("description") != description:
            print(f"Cảnh báo: {sid} đã có nhãn nhưng mô tả thay đổi; kiểm tra lại nhãn.", file=sys.stderr)
        scenarios.append({
            "id": sid,
            "description": description,
            "learner_state": state.to_dict(),
            "context": context.to_dict(),
            "expert_labels": old.get("expert_labels", []),
        })
    return {
        "version": 2,
        "description": ("Simulated learner states for Phase 5 decision evaluation, generated by "
                        "evaluation/build_scenarios.py by replaying learning histories through the real engine, "
                        "executor and student model. Annotate expert_labels independently with "
                        "evaluation/annotation.py (see evaluation/decision_rubric.md)."),
        "scenarios": scenarios,
    }


def main() -> int:
    qb = QuestionBank()
    existing: dict[str, Any] = {}
    if OUT_PATH.exists():
        with open(OUT_PATH, encoding="utf-8") as f:
            existing = {s["id"]: s for s in json.load(f).get("scenarios", [])}
    data = build(qb, existing)
    with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2).replace("\n", "\r\n") + "\r\n")
    print(f"{len(data['scenarios'])} scenarios -> {OUT_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
