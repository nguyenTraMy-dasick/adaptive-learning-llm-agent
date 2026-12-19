"""Thành viên 3: Phase 5 — chạy các policy trên cùng bộ learner state mô phỏng.

Mỗi scenario trong evaluation/decision_scenarios.json gồm learner_state, context và
expert_labels. Với mỗi scenario, mọi policy nhận CÙNG state, CÙNG context và CÙNG
available_actions (sinh bởi action_space.build_available_actions).

Ví dụ:
    python evaluation/run_decision_evaluation.py
    python evaluation/run_decision_evaluation.py --policies random,rule --random-repeats 50
    python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 3   # cần .env
    # thí nghiệm khám phá sau feedback 2 (prompt nhấn mạnh mục tiêu dài hạn), ghi ra file riêng:
    python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 1 \
        --prompt-variant coverage --out results/decision_eval_prompt_coverage.json

Kết quả ghi ra results/decision_eval.json (từng quyết định + tổng hợp) và in bảng tóm tắt.
Không cần StudentModel / ActionExecutor (Thành viên 2).
"""
from __future__ import annotations

import argparse
import itertools
import json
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
from adaptive_learning.policies import (  # noqa: E402
    BasePolicy,
    PolicyUnavailableError,
    DecisionContext,
    LLMPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)
from adaptive_learning.policies.llm_clients import OpenAICompatibleClient, load_env_file  # noqa: E402
from adaptive_learning.policies.llm_policy import PROMPT_VARIANTS  # noqa: E402
from adaptive_learning.question_bank import QuestionBank  # noqa: E402
from adaptive_learning.schemas import LearnerState  # noqa: E402
from metrics import (  # noqa: E402
    auto_flags,
    decision_consistency,
    scenario_agreement,
    summarize_decisions,
    wilcoxon_signed_rank,
)

DEFAULT_SCENARIOS = PROJECT_ROOT / "evaluation" / "decision_scenarios.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "decision_eval.json"


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["scenarios"] if isinstance(data, dict) else data


def evaluate_policy(
    policy: BasePolicy,
    scenarios: list[dict[str, Any]],
    question_bank: QuestionBank,
    run_id: int = 0,
    policy_key: str | None = None,
    done: dict[tuple[str, int, str], dict[str, Any]] | None = None,
    checkpoint: Path | None = None,
) -> list[dict[str, Any]]:
    """Chạy policy trên mọi scenario. Với `done`/`checkpoint` (dùng cho LLM): bỏ qua các quyết
    định đã có, và ghi nối từng quyết định mới vào checkpoint để --resume khi bị dừng."""
    policy_key = policy_key or policy.name
    done = done or {}
    model = getattr(getattr(policy, "model_client", None), "model", None)
    records = []
    for sc in scenarios:
        key = (policy_key, run_id, sc["id"])
        if key in done:
            records.append(done[key])
            continue
        state = LearnerState.from_dict(sc["learner_state"])
        context = DecisionContext.from_dict(sc.get("context"))
        actions = build_available_actions(state, question_bank, context)
        action_dicts = [a.to_dict() for a in actions]
        error = None
        try:
            decision = policy.select_action(state, actions, context)
            valid = BasePolicy.validate(decision, actions)
            decision_dict = decision.to_dict()
        except PolicyUnavailableError:
            raise  # lỗi API/quota: dừng, không tính là quyết định sai
        except Exception as exc:  # LLM trả lời sai định dạng... → quyết định invalid
            valid, decision_dict, error = False, None, f"{type(exc).__name__}: {exc}"
        trace = getattr(policy, "last_trace", None)
        record = {
            "scenario": sc["id"],
            "run": run_id,
            "policy": policy.name,
            "policy_key": policy_key,
            "valid": valid,
            "decision": decision_dict,
            "error": error,
            "agreement": scenario_agreement(decision_dict if valid else None, sc.get("expert_labels", [])),
            "flags": auto_flags(decision_dict if valid else None, state.mastery, sc.get("context") or {}, action_dicts),
            "n_available_actions": len(actions),
            "llm_fallback_used": bool(trace.get("fallback_used")) if isinstance(trace, dict) and trace else None,
        }
        if model:
            record["llm_model"] = model
            record["prompt_variant"] = getattr(policy, "prompt_variant", "base")
        records.append(record)
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def checkpoint_path(out: Path) -> Path:
    return out.with_name(out.stem + ".partial.jsonl")


def load_checkpoint(path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    done: dict[tuple[str, int, str], dict[str, Any]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["policy_key"], int(r["run"]), r["scenario"])] = r
    return done


def build_policies(names: list[str], question_bank: QuestionBank, llm_client: Any = None,
                   prompt_variant: str = "base") -> dict[str, BasePolicy]:
    """Policy tất định (rule, llm). Random được tạo theo từng seed trong run_evaluation."""
    policies: dict[str, BasePolicy] = {}
    for name in names:
        if name == "random":
            continue
        if name == "rule":
            policies[name] = RuleBasedPolicy(concept_graph=question_bank.concept_graph)
        elif name == "llm":
            if llm_client is None:
                load_env_file(PROJECT_ROOT / ".env")
                llm_client = OpenAICompatibleClient.from_env()
            policies[name] = LLMPolicy(llm_client, concept_graph=question_bank.concept_graph,
                                       prompt_variant=prompt_variant)
        else:
            raise SystemExit(f"Unknown policy {name!r}; choose from random, rule, llm")
    return policies


def per_scenario_agreement(records: list[dict[str, Any]], metric: str) -> dict[str, float]:
    """Trung bình agreement (qua các lần chạy) cho từng scenario có nhãn."""
    values: dict[str, list[float]] = {}
    for r in records:
        if r.get("agreement"):
            values.setdefault(r["scenario"], []).append(r["agreement"][metric])
    return {sid: sum(v) / len(v) for sid, v in values.items()}


def consistency_by_scenario(records: list[dict[str, Any]]) -> float | None:
    """Độ ổn định trung bình qua scenario; None nếu mỗi scenario chỉ chạy một lần."""
    by_scenario: dict[str, list[Any]] = {}
    for r in records:
        by_scenario.setdefault(r["scenario"], []).append(r["decision"] if r["valid"] else None)
    if not by_scenario or all(len(v) < 2 for v in by_scenario.values()):
        return None
    scores = [decision_consistency(v) for v in by_scenario.values()]
    return sum(scores) / len(scores)


def compare_policies(records_by_policy: dict[str, list[dict[str, Any]]], metric: str) -> list[dict[str, Any]]:
    """Wilcoxon ghép cặp theo scenario trên agreement (chỉ các scenario có nhãn)."""
    per = {name: per_scenario_agreement(recs, metric) for name, recs in records_by_policy.items()}
    out = []
    for a, b in itertools.combinations(per, 2):
        common = sorted(set(per[a]) & set(per[b]))
        if not common:
            continue
        test = wilcoxon_signed_rank([per[a][s] for s in common], [per[b][s] for s in common])
        out.append({"policies": [a, b], "metric": metric, **test})
    return out


def run_evaluation(
    names: list[str],
    scenarios: list[dict[str, Any]],
    question_bank: QuestionBank,
    seed: int = 0,
    random_repeats: int = 20,
    llm_repeats: int = 3,
    llm_client: Any = None,
    done: dict[tuple[str, int, str], dict[str, Any]] | None = None,
    checkpoint: Path | None = None,
    prompt_variant: str = "base",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    policies = build_policies(names, question_bank, llm_client, prompt_variant)
    if "llm" in policies and done:
        current = getattr(policies["llm"].model_client, "model", None)
        previous = {r.get("llm_model") for r in done.values() if r.get("llm_model")}
        if current and previous and previous != {current}:
            raise SystemExit(f"Checkpoint được chạy với model {sorted(previous)}, nhưng .env đang là {current!r}. "
                             "Đổi lại LLM_MODEL cho khớp, hoặc chạy lại từ đầu (bỏ --resume).")
    records_by_policy: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        if name == "random":
            records = []
            for i in range(random_repeats):
                records += evaluate_policy(RandomPolicy(seed=seed + i), scenarios, question_bank, run_id=i)
        elif name == "llm":
            records = []
            for i in range(llm_repeats):  # LLM có thể trả lời khác nhau giữa các lần chạy
                records += evaluate_policy(policies[name], scenarios, question_bank, run_id=i,
                                           policy_key="llm", done=done, checkpoint=checkpoint)
        else:
            records = evaluate_policy(policies[name], scenarios, question_bank)
        records_by_policy[policies[name].name if name in policies else "random"] = records

    summaries: dict[str, Any] = {}
    for name, records in records_by_policy.items():
        summary = summarize_decisions(records)
        summary["consistency"] = consistency_by_scenario(records)
        summaries[name] = summary
    comparisons = {m: compare_policies(records_by_policy, m) for m in ("acceptable", "exact")}
    all_records = [r for recs in records_by_policy.values() for r in recs]
    return all_records, summaries, comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5: đánh giá quyết định của các policy.")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--policies", default="random,rule", help="Danh sách cách nhau bởi dấu phẩy: random,rule,llm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-repeats", type=int, default=20, help="Số lần chạy RandomPolicy (seed, seed+1, ...)")
    parser.add_argument("--llm-repeats", type=int, default=3, help="Số lần chạy LLM trên mỗi scenario")
    parser.add_argument("--primary-metric", choices=["acceptable", "exact"], default="acceptable",
                        help="Chỉ số chính (chốt trước khi xem kết quả)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true",
                        help="Dùng lại các quyết định LLM đã có trong <out>.partial.jsonl (sau khi bị dừng vì quota/mạng)")
    parser.add_argument("--prompt-variant", default="base", choices=PROMPT_VARIANTS,
                        help="Biến thể prompt của LLM (base = prompt chính; coverage = thí nghiệm khám phá). "
                             "Nên ghi ra file --out riêng.")
    args = parser.parse_args(argv)

    question_bank = QuestionBank()
    scenarios = load_scenarios(args.scenarios)
    names = [n.strip() for n in args.policies.split(",") if n.strip()]
    ckpt = checkpoint_path(args.out)
    done = load_checkpoint(ckpt) if args.resume else {}
    if args.resume:
        print(f"--resume: dùng lại {len(done)} quyết định LLM đã có trong {ckpt.name}")
    elif ckpt.exists() and "llm" in names:
        ckpt.unlink()  # lượt chạy mới: bỏ tiến độ cũ
    try:
        records, summaries, comparisons = run_evaluation(
            names, scenarios, question_bank, args.seed, args.random_repeats, args.llm_repeats,
            done=done, checkpoint=ckpt if "llm" in names else None, prompt_variant=args.prompt_variant,
        )
    except PolicyUnavailableError as exc:
        saved = len(load_checkpoint(ckpt))
        print(f"\nDừng vì không gọi được LLM: {exc}\n"
              f"Đã lưu {saved} quyết định LLM vào {ckpt.name}. Khi quota được làm mới (hoặc mạng ổn định), "
              "chạy lại ĐÚNG lệnh vừa rồi và thêm --resume.", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"primary_metric": args.primary_metric, "summary": summaries, "comparisons": comparisons,
                   "records": records}, f, ensure_ascii=False, indent=2)
    try:
        ckpt.unlink()  # đã có kết quả đầy đủ
    except OSError:
        pass

    try:
        shown = args.out.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        shown = args.out
    print(f"Scenarios: {len(scenarios)} | chỉ số chính: {args.primary_metric}_agreement | kết quả: {shown}")
    for name, s in summaries.items():
        print(f"\n[{name}] n={s['n']} valid_rate={s['valid_rate']:.2f} labeled={s['labeled_scenarios']}"
              + (f" consistency={s['consistency']:.2f}" if s.get("consistency") is not None else ""))
        if s["labeled_scenarios"]:
            print(f"  agreement exact={s['exact_agreement']:.2f} acceptable={s['acceptable_agreement']:.2f} "
                  f"type={s['type_agreement']:.2f}")
        print("  action types: " + ", ".join(f"{k} {v:.0%}" for k, v in s["action_type_distribution"].items()))
        if s["flag_rate"]:
            print("  auto flags:   " + ", ".join(f"{k} {v:.0%}" for k, v in s["flag_rate"].items()))
    primary = comparisons.get(args.primary_metric, [])
    if primary:
        print(f"\nSo sánh ghép cặp theo scenario (Wilcoxon, {args.primary_metric}_agreement):")
        for c in primary:
            a, b = c["policies"]
            print(f"  {a} vs {b}: n={c['n_pairs']} chênh lệch TB={c['mean_diff']:+.3f} "
                  f"({a} tốt hơn {c['x_better']}, {b} tốt hơn {c['y_better']}) p={c['p_value']:.4f}")
    if not any(s["labeled_scenarios"] for s in summaries.values()):
        print("\nChưa có nhãn expert trong scenarios nên chưa tính agreement (xem decision_rubric.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
