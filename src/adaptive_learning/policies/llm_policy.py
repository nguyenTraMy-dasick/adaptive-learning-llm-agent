"""Thành viên 3: Policy C — LLM Agent. Model chỉ *đề xuất* action.

Luồng một lần ra quyết định:
1. Serialize learner state + DecisionContext + danh sách available_actions (đánh số)
   thành prompt. Không gửi câu hỏi, đáp án đúng hay giải thích của question bank.
2. Gọi `model_client(messages) -> str` (callable được inject, không gắn với nhà cung cấp).
3. Parse JSON `{"action_index": <số>, "rationale": "..."}`; LLM chọn theo *số thứ tự*
   nên không thể bịa concept hay difficulty ngoài danh sách.
4. Output sai định dạng hoặc chọn ngoài danh sách → gửi lại lỗi cho model, thử tối đa
   `max_retries` lần. Vẫn lỗi → dùng `fallback_policy` nếu có, nếu không raise
   LLMDecisionError (engine ghi nhận bước đó là invalid).
5. Lỗi gọi API (mạng, quota... sau khi client đã tự thử lại) → raise PolicyUnavailableError:
   đây không phải quyết định sai của LLM nên engine dừng chạy thay vì ghi lượt invalid.

Model không chấm câu trả lời và không cập nhật mastery. Rationale chỉ để phân tích.
Prompt cố ý KHÔNG chứa ngưỡng mastery của rule-based policy, để LLM tự ra quyết định.
Toàn bộ quá trình gọi (prompt, output thô, lỗi parse, fallback) được lưu ở `last_trace`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Sequence

from adaptive_learning.policies.base import BasePolicy, DecisionContext, PolicyUnavailableError, to_decision
from adaptive_learning.schemas import Action, LearnerState, PolicyDecision

Message = Mapping[str, str]
ModelClient = Callable[[Sequence[Message]], str]

SYSTEM_PROMPT = """You are the pedagogical decision module of an adaptive tutoring system for introductory Python.
At each step you choose exactly ONE next instructional action for the learner from a list of available actions.
You do not write questions, grade answers or update the learner model; other components do that.

Action types:
- ASK: give the learner a multiple-choice question on the concept at the given difficulty (Easy, Medium, Hard).
- HINT: give a hint about the most recent question on the focus concept.
- EXPLAIN: give an explanation of the focus concept.
- REVIEW_PREREQUISITE: switch to reviewing a prerequisite concept of the current focus concept.
- ADVANCE: move on to a new focus concept.

Goal: help the learner master all concepts efficiently, taking into account the prerequisite structure,
the learner's mastery estimates, recent mistakes and recent actions.

Reply with a single JSON object and nothing else:
{"action_index": <number of the chosen action>, "rationale": "<one or two sentences>"}"""

# Biến thể prompt dùng cho thí nghiệm khám phá sau feedback 2 (KHÔNG thay prompt chính).
# Kiểm tra giả thuyết: LLM kém ở Phase 6 vì prompt chưa nhấn mạnh mục tiêu dài hạn (phủ hết
# curriculum trong ngân sách lượt) và vai trò của tiên quyết. Vẫn không đưa ngưỡng của rule-based.
COVERAGE_ADDENDUM = """

Long-term objective (important):
- The session has a limited budget of steps. Mastery is measured over ALL concepts in the curriculum,
  so time spent on one concept is time not spent on the others. Avoid spending many consecutive steps
  on a concept the learner already handles reasonably well; move on with ADVANCE once there is enough evidence.
- Hints and explanations help with a specific difficulty; they are not a substitute for practice questions
  and they do not by themselves produce evidence of mastery.
- When the learner struggles on the focus concept and one of its prerequisites has a low mastery estimate,
  consider REVIEW_PREREQUISITE before more help on the focus concept.
- Increase question difficulty gradually; one correct answer at a lower level is not enough evidence to jump to Hard."""

PROMPT_VARIANTS = ("base", "coverage")


def system_prompt_for(variant: str = "base") -> str:
    """System prompt theo biến thể. "base" là prompt của mọi kết quả chính trong báo cáo."""
    if variant == "base":
        return SYSTEM_PROMPT
    if variant == "coverage":
        return SYSTEM_PROMPT.replace("\n\nReply with a single JSON", COVERAGE_ADDENDUM + "\n\nReply with a single JSON", 1)
    raise ValueError(f"Unknown prompt variant {variant!r}; choose from {', '.join(PROMPT_VARIANTS)}")


class LLMDecisionError(RuntimeError):
    """LLM không trả về action hợp lệ sau mọi lần thử và không có fallback."""


def _format_mastery(value: float | None) -> str:
    return "not assessed" if value is None else f"{value:.2f}"


def build_user_prompt(
    learner_state: LearnerState,
    available_actions: Sequence[Action],
    context: DecisionContext | None = None,
    concept_graph: Any = None,
    max_history: int = 5,
    session_budget: int | None = None,
) -> str:
    """Tạo nội dung user prompt; tách riêng để test và để đưa vào báo cáo.

    `session_budget` (chỉ dùng ở biến thể prompt "coverage"): thêm dòng ngân sách lượt còn lại.
    Để None thì prompt giống hệt prompt chính.
    """
    context = context or DecisionContext()
    lines: list[str] = []

    if concept_graph is not None:
        lines.append("Concepts in curriculum order (prerequisites in brackets):")
        for concept in concept_graph.topological_sort():
            prereqs = ", ".join(concept_graph.get_prerequisites(concept)) or "none"
            lines.append(f"- {concept} [{prereqs}]")
        lines.append("")
        concepts = list(concept_graph.topological_sort())
    else:
        concepts = list(learner_state.mastery.keys())

    lines.append("Learner mastery estimates (0 = not mastered, 1 = fully mastered):")
    for concept in concepts:
        lines.append(f"- {concept}: {_format_mastery(learner_state.mastery.get(concept))}")
    extra = [c for c in learner_state.mastery if c not in concepts]
    for concept in extra:
        lines.append(f"- {concept}: {_format_mastery(learner_state.mastery[concept])}")
    lines.append("")

    lines.append("Session context:")
    lines.append(f"- Focus concept: {context.focus_concept or 'none (session start)'}")
    lines.append(f"- Steps taken so far: {context.step}")
    if session_budget is not None:
        lines.append(f"- Session budget: {session_budget} steps ({max(session_budget - context.step, 0)} remaining)")
    if context.last_action is not None:
        la = context.last_action
        detail = " ".join(x for x in (la.concept, la.difficulty) if x)
        lines.append(f"- Previous action: {la.action_type.value} {detail}".rstrip())
    if context.last_question_id is not None:
        result = {True: "correct", False: "wrong", None: "not graded"}[context.last_correct]
        lines.append(
            f"- Most recent question: {context.last_question_id} on {context.last_question_concept} -> {result}"
        )
    lines.append(f"- Questions answered in total: {len(learner_state.attempted_question_ids)}")
    lines.append("")

    recent_errors = list(learner_state.recent_errors)[-max_history:]
    recent_actions = list(learner_state.recent_actions)[-max_history:]
    lines.append("Recent mistakes (oldest first):")
    lines.extend(f"- {e}" for e in recent_errors) if recent_errors else lines.append("- none")
    lines.append("Recent actions (oldest first):")
    lines.extend(f"- {a}" for a in recent_actions) if recent_actions else lines.append("- none")
    lines.append("")

    lines.append("Available actions (choose exactly one by its number):")
    for i, action in enumerate(available_actions):
        parts = [action.action_type.value]
        if action.concept:
            parts.append(f"concept={action.concept}")
        if action.difficulty:
            parts.append(f"difficulty={action.difficulty}")
        lines.append(f"{i}. " + " ".join(parts))
    return "\n".join(lines)


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_decision(raw: str, available_actions: Sequence[Action]) -> tuple[Action, str]:
    """Parse output của model thành (action, rationale); raise ValueError nếu không hợp lệ.

    Chấp nhận JSON thuần hoặc JSON nằm trong khối ```json ... ```. Trường bắt buộc là
    `action_index` (int hoặc chuỗi số); `rationale` là tùy chọn.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty response")
    match = _JSON_OBJECT.search(raw)
    if not match:
        raise ValueError("no JSON object found in response")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or "action_index" not in data:
        raise ValueError('JSON must contain "action_index"')

    index = data["action_index"]
    if isinstance(index, bool):
        raise ValueError("action_index must be an integer")
    if isinstance(index, str) and index.strip().lstrip("-").isdigit():
        index = int(index.strip())
    if isinstance(index, float) and index.is_integer():
        index = int(index)
    if not isinstance(index, int):
        raise ValueError("action_index must be an integer")
    if not 0 <= index < len(available_actions):
        raise ValueError(f"action_index {index} is out of range 0..{len(available_actions) - 1}")

    rationale = data.get("rationale", "")
    return available_actions[index], rationale if isinstance(rationale, str) else json.dumps(rationale)


class LLMPolicy(BasePolicy):
    name = "llm"

    def __init__(
        self,
        model_client: ModelClient,
        concept_graph: Any = None,
        max_retries: int = 2,
        fallback_policy: BasePolicy | None = None,
        max_history: int = 5,
        system_prompt: str | None = None,
        prompt_variant: str = "base",
        session_budget: int | None = None,
    ) -> None:
        """
        Args:
            model_client: callable nhận list message {"role", "content"} và trả về text.
                Xem `llm_clients.OpenAICompatibleClient`, hoặc truyền hàm giả khi test.
            concept_graph: ConceptGraph để đưa cấu trúc tiên quyết vào prompt (nên có).
            max_retries: số lần hỏi lại khi output không hợp lệ (tổng số lần gọi = 1 + max_retries).
            fallback_policy: policy dùng khi LLM vẫn lỗi; None thì raise LLMDecisionError.
            max_history: số mục recent_errors / recent_actions đưa vào prompt.
            system_prompt: ghi đè hoàn toàn system prompt (None = theo prompt_variant).
            prompt_variant: "base" (prompt chính) hoặc "coverage" (thí nghiệm khám phá, xem COVERAGE_ADDENDUM).
            session_budget: tổng số lượt của phiên; chỉ đưa vào prompt ở biến thể "coverage".
        """
        if not callable(model_client):
            raise TypeError("model_client must be callable: (messages) -> str")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.model_client = model_client
        self.concept_graph = concept_graph
        self.max_retries = max_retries
        self.fallback_policy = fallback_policy
        self.max_history = max_history
        self.prompt_variant = prompt_variant
        self.system_prompt = system_prompt if system_prompt is not None else system_prompt_for(prompt_variant)
        self.session_budget = session_budget if prompt_variant == "coverage" else None
        self.last_trace: dict[str, Any] = {}

    def select_action(
        self,
        learner_state: LearnerState,
        available_actions: tuple[Action, ...],
        context: DecisionContext | None = None,
    ) -> PolicyDecision:
        self._require_actions(available_actions)
        if len(available_actions) == 1:
            # Chỉ có một lựa chọn (ví dụ đầu phiên): không cần hỏi model, tiết kiệm quota.
            self.last_trace = {"prompt": None, "attempts": [], "fallback_used": False, "skipped": "single action"}
            return to_decision(available_actions[0], "only one available action")
        prompt = build_user_prompt(
            learner_state, available_actions, context, self.concept_graph, self.max_history,
            session_budget=self.session_budget,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        attempts: list[dict[str, Any]] = []
        self.last_trace = {"prompt": prompt, "attempts": attempts, "fallback_used": False}

        for _ in range(self.max_retries + 1):
            try:
                raw = self.model_client(list(messages))
            except Exception as exc:  # lỗi mạng / API / quota: không tính là quyết định sai
                attempts.append({"raw": None, "error": f"client error: {type(exc).__name__}: {exc}"})
                raise PolicyUnavailableError(f"LLM API unavailable: {type(exc).__name__}: {exc}") from exc
            try:
                action, rationale = parse_decision(raw, available_actions)
            except ValueError as exc:
                attempts.append({"raw": raw, "error": str(exc)})
                messages.append({"role": "assistant", "content": raw if isinstance(raw, str) else str(raw)})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your reply was invalid: {exc}. Reply again with only a JSON object "
                        f'{{"action_index": <0..{len(available_actions) - 1}>, "rationale": "..."}}.'
                    ),
                })
                continue
            attempts.append({"raw": raw, "error": None})
            return to_decision(action, rationale)

        if self.fallback_policy is not None:
            self.last_trace["fallback_used"] = True
            decision = self.fallback_policy.select_action(learner_state, available_actions, context)
            return PolicyDecision(
                action_type=decision.action_type,
                concept=decision.concept,
                difficulty=decision.difficulty,
                rationale=f"[fallback:{self.fallback_policy.name}] {decision.rationale}",
            )
        raise LLMDecisionError(
            f"LLM gave no valid action after {len(attempts)} attempt(s): {attempts[-1]['error'] if attempts else ''}"
        )
