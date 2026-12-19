"""Thành viên 3: Phase 6 — so sánh hiệu quả học giữa các policy bằng learner mô phỏng.

Mỗi phiên: một policy × một hồ sơ learner (data/simulated_learners.json) × một seed.
Mọi policy dùng CÙNG QuestionBank, StudentModel, ActionExecutor (Thành viên 2), action space,
ngân sách lượt (max_steps) và cùng seed learner, chỉ khác cách chọn action.

Đo cho mỗi phiên:
- pre / post: điểm kỳ vọng trên toàn bộ question bank theo kiến thức thật của learner
  (xem evaluation/simulated_learner.py); gain = post - pre; normalized_gain.
- n_questions, efficiency = gain / n_questions, gain_per_turn = gain / số lượt.
- goal_reached và steps_to_goal (mọi concept đạt mastery_goal theo StudentModel).
- invalid_turns (quan trọng với LLM policy).
So sánh giữa policy: Wilcoxon signed-rank ghép cặp theo (learner, seed) trên gain.

Ví dụ:
    python evaluation/run_learning_experiment.py
    python evaluation/run_learning_experiment.py --policies random,rule --repeats 30
    python evaluation/run_learning_experiment.py --gain-scales 0.5,1,2              # phân tích độ nhạy
    python evaluation/run_learning_experiment.py --policies random,rule,llm --llm-repeats 3 --log-dir results/sessions

Bổ sung sau feedback 2 (xem docs/RUN_GUIDE_FEEDBACK2.md):
    # độ nhạy cho LLM (hệ số học × 0.5 và × 2)
    python evaluation/run_learning_experiment.py --policies random,rule,llm --gain-scales 0.5,2 \
        --out results/learning_experiment_llm_sensitivity.json --log-dir results/sessions
    # giả định có lợi cho LLM: HINT và EXPLAIN hiệu quả gấp đôi
    python evaluation/run_learning_experiment.py --policies random,rule,llm --variant high_support_value \
        --out results/learning_experiment_high_support.json --log-dir results/sessions
    # đảo giả định: luyện tập hiệu quả hơn giải thích (practice 0.15, explain 0.10 với learner mặc định)
    python evaluation/run_learning_experiment.py --policies random,rule,llm --variant practice_over_explain \
        --out results/learning_experiment_practice_over_explain.json --log-dir results/sessions
    # thêm seed cho LLM, dùng lại 18 phiên LLM đã có (chỉ chạy seed 3..9)
    python evaluation/run_learning_experiment.py --policies random,rule,llm --llm-repeats 10 \
        --reuse results/learning_experiment_final.json --out results/learning_experiment_llm10.json
    # thí nghiệm khám phá: biến thể prompt nhấn mạnh mục tiêu phủ curriculum
    python evaluation/run_learning_experiment.py --policies random,rule,llm --prompt-variant coverage \
        --out results/learning_experiment_prompt_coverage.json --log-dir results/sessions

LLM: mỗi lượt là một lần gọi API (max_steps × số learner × repeats lần), nên thử repeats nhỏ trước.
Kết quả là bằng chứng trên MÔ PHỎNG, không thay cho thí nghiệm với người học thật.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from dataclasses import replace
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

from adaptive_learning.action_executor import ActionExecutor  # noqa: E402
from adaptive_learning.engine import LearningEngine  # noqa: E402
from adaptive_learning.policies import (  # noqa: E402
    BasePolicy,
    PolicyUnavailableError,
    LLMPolicy,
    RandomPolicy,
    RuleBasedPolicy,
    RuleConfig,
)
from adaptive_learning.policies.llm_clients import OpenAICompatibleClient, load_env_file  # noqa: E402
from adaptive_learning.policies.llm_policy import PROMPT_VARIANTS  # noqa: E402
from adaptive_learning.question_bank import QuestionBank  # noqa: E402
from adaptive_learning.schemas import LearnerState  # noqa: E402
from adaptive_learning.student_model import StudentModel  # noqa: E402
from metrics import efficiency, learning_gain, normalized_gain, wilcoxon_signed_rank  # noqa: E402
from simulated_learner import LearnerProfile, SimulatedLearner, load_profiles  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment_config.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "learning_experiment.json"
POLICY_NAMES = ("random", "rule", "llm")


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_policy(name: str, seed: int, question_bank: QuestionBank, config: dict[str, Any],
                llm_client: Any = None, prompt_variant: str = "base") -> BasePolicy:
    graph = question_bank.concept_graph
    rule = RuleBasedPolicy(RuleConfig(**config.get("rule_config", {})), concept_graph=graph)
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "rule":
        return rule
    if name == "llm":
        if llm_client is None:
            raise ValueError("LLM policy needs a model client")
        llm_cfg = config.get("llm", {})
        return LLMPolicy(
            llm_client,
            concept_graph=graph,
            max_retries=int(llm_cfg.get("max_retries", 2)),
            fallback_policy=rule if llm_cfg.get("fallback_to_rule") else None,
            prompt_variant=prompt_variant,
            session_budget=int(config.get("max_steps", 60)),
        )
    raise ValueError(f"Unknown policy {name!r}; choose from {', '.join(POLICY_NAMES)}")


def run_session(
    policy: BasePolicy,
    profile: LearnerProfile,
    seed: int,
    question_bank: QuestionBank,
    config: dict[str, Any],
    log_path: Path | None = None,
) -> dict[str, Any]:
    learner = SimulatedLearner(profile, question_bank, seed=seed)
    executor = ActionExecutor(
        question_bank,
        StudentModel(**config.get("student_model", {})),
        question_strategy=config.get("question_strategy", "first"),
    )
    engine = LearningEngine(policy, question_bank, executor, mastery_goal=float(config.get("mastery_goal", 0.85)))

    steps_to_goal: list[int] = []

    def on_turn(result) -> None:
        learner.observe(result)
        state = result.updated_state
        if not steps_to_goal and state is not None and engine.goal_reached(state):
            steps_to_goal.append(len(engine.logs))

    pre = learner.expected_test_score()
    session = engine.run_session(
        LearnerState(),
        respond=learner.respond,
        max_steps=int(config.get("max_steps", 60)),
        max_turns_without_question=config.get("max_turns_without_question"),
        on_turn=on_turn,
    )
    post = learner.expected_test_score()
    if log_path is not None:
        engine.write_log(log_path)

    n_questions = len(session.final_state.attempted_question_ids)
    turns = len(session.logs)
    gain = learning_gain(pre, post)
    action_counts: dict[str, int] = {}
    for log in session.logs:
        if log.result.valid and log.result.decision is not None:
            key = log.result.decision.action_type.value
            action_counts[key] = action_counts.get(key, 0) + 1
    return {
        "policy": policy.name,
        "learner": profile.id,
        "seed": seed,
        "pre": pre,
        "post": post,
        "gain": gain,
        "normalized_gain": normalized_gain(pre, post),
        "n_questions": n_questions,
        "turns": turns,
        "efficiency": efficiency(gain, n_questions),
        "gain_per_turn": gain / turns if turns else None,
        "goal_reached": bool(steps_to_goal) or session.stop_reason == "goal_reached",
        "steps_to_goal": steps_to_goal[0] if steps_to_goal else None,
        "invalid_turns": sum(not log.result.valid for log in session.logs),
        "stop_reason": session.stop_reason,
        "concepts_mastered_model": sum(
            session.final_state.mastery.get(c, 0.0) >= engine.mastery_goal for c in question_bank.get_all_concepts()
        ),
        "action_counts": action_counts,
        "final_knowledge": learner.knowledge,
    }


def _mean_sd(values: list[float]) -> dict[str, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values)}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("gain", "normalized_gain", "n_questions", "efficiency", "gain_per_turn", "steps_to_goal",
              "invalid_turns", "concepts_mastered_model")
    summary: dict[str, Any] = {}
    for policy in dict.fromkeys(r["policy"] for r in records):
        rows = [r for r in records if r["policy"] == policy]
        entry = {f: _mean_sd([r[f] for r in rows]) for f in fields}
        entry["goal_reached_rate"] = sum(r["goal_reached"] for r in rows) / len(rows)
        entry["by_learner"] = {
            learner: _mean_sd([r["gain"] for r in rows if r["learner"] == learner])
            for learner in dict.fromkeys(r["learner"] for r in rows)
        }
        summary[policy] = entry
    return summary


def _fmt(stat: dict[str, Any], digits: int = 3) -> str:
    if stat["mean"] is None:
        return "-"
    return f"{stat['mean']:.{digits}f}±{stat['sd']:.{digits}f}"


GAIN_FIELDS = ("practice_gain", "explain_gain", "hint_gain", "review_gain")


def scale_profile(profile: LearnerProfile, scale: float) -> LearnerProfile:
    """Nhân mọi hệ số học của learner với `scale` (phân tích độ nhạy), chặn ở 1.0."""
    if scale == 1.0:
        return profile
    return replace(profile, **{f: min(1.0, getattr(profile, f) * scale) for f in GAIN_FIELDS})


# Biến thể giả định của learner mô phỏng: nhân từng hệ số học RIÊNG (giữ khác biệt giữa các hồ sơ,
# ví dụ fast_learner vẫn học nhanh gấp đôi). "base" = giả định chính của báo cáo.
LEARNER_VARIANTS: dict[str, dict[str, float]] = {
    "base": {},
    # Đảo thứ tự giả định explain_gain (0.15) > practice_gain (0.10): luyện tập hiệu quả hơn giải thích.
    "practice_over_explain": {"practice_gain": 1.5, "explain_gain": 2.0 / 3.0},
    # Kiểm tra bất lợi cho kết luận chính: HINT và EXPLAIN hiệu quả gấp đôi (có lợi cho kiểu dạy của LLM,
    # vốn dùng HINT/EXPLAIN ở khoảng 69% số lượt). Nếu rule-based vẫn hơn LLM thì kết luận bền hơn.
    "high_support_value": {"explain_gain": 2.0, "hint_gain": 2.0},
}


def parse_field_scales(text: str) -> dict[str, float]:
    """"explain_gain=0.5,hint_gain=0.5" -> {"explain_gain": 0.5, "hint_gain": 0.5}."""
    out: dict[str, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        key, _, value = item.partition("=")
        key = key.strip()
        if key not in GAIN_FIELDS:
            raise ValueError(f"Unknown learning field {key!r}; choose from {', '.join(GAIN_FIELDS)}")
        out[key] = float(value)
    return out


def apply_variant(profile: LearnerProfile, field_scales: dict[str, float]) -> LearnerProfile:
    """Nhân từng hệ số học theo `field_scales`, chặn ở 1.0."""
    if not field_scales:
        return profile
    return replace(profile, **{f: min(1.0, getattr(profile, f) * k) for f, k in field_scales.items()})


def compare_sessions(records: list[dict[str, Any]], metric: str = "gain") -> list[dict[str, Any]]:
    """Wilcoxon ghép cặp theo (learner, seed) giữa từng cặp policy."""
    by_policy: dict[str, dict[tuple[str, int], float]] = {}
    for r in records:
        if r.get(metric) is not None:
            by_policy.setdefault(r["policy"], {})[(r["learner"], r["seed"])] = r[metric]
    out = []
    for a, b in itertools.combinations(by_policy, 2):
        keys = sorted(set(by_policy[a]) & set(by_policy[b]))
        if not keys:
            continue
        test = wilcoxon_signed_rank([by_policy[a][k] for k in keys], [by_policy[b][k] for k in keys])
        out.append({"policies": [a, b], "metric": metric, **test})
    return out


def run_experiment(
    policies: list[str],
    profiles: list[LearnerProfile],
    question_bank: QuestionBank,
    config: dict[str, Any],
    repeats: int,
    llm_repeats: int,
    gain_scale: float = 1.0,
    llm_client: Any = None,
    log_dir: Path | None = None,
    done: dict[tuple, dict[str, Any]] | None = None,
    checkpoint: Path | None = None,
    variant: str = "base",
    field_scales: dict[str, float] | None = None,
    prompt_variant: str = "base",
) -> list[dict[str, Any]]:
    """Chạy mọi phiên. `done` là các phiên đã có (từ checkpoint) sẽ được dùng lại, không chạy lại.
    Mỗi phiên xong được ghi nối vào `checkpoint` (JSONL) để có thể --resume khi bị dừng."""
    base_seed = int(config.get("seed", 0))
    done = done or {}
    records: list[dict[str, Any]] = []
    for name in policies:
        n_seeds = min(repeats, llm_repeats) if name == "llm" else repeats
        pv = prompt_variant if name == "llm" else "base"
        for profile in profiles:
            scaled = scale_profile(apply_variant(profile, field_scales or {}), gain_scale)
            for i in range(n_seeds):
                seed = base_seed + i
                key = session_key(name, profile.id, seed, gain_scale, variant, pv)
                if key in done:
                    records.append(done[key])
                    continue
                policy = make_policy(name, seed, question_bank, config, llm_client, prompt_variant=pv)
                log_path = None
                if log_dir is not None:
                    suffix = "" if gain_scale == 1.0 else f"_x{gain_scale:g}"
                    suffix += "" if variant == "base" else f"_{variant}"
                    suffix += "" if pv == "base" else f"_prompt-{pv}"
                    log_path = log_dir / name / f"{profile.id}_seed{seed}{suffix}.jsonl"
                record = run_session(policy, scaled, seed, question_bank, config, log_path)
                record["gain_scale"] = gain_scale
                record["policy_key"] = name
                record["variant"] = variant
                record["prompt_variant"] = pv
                if name == "llm" and getattr(llm_client, "model", None):
                    record["llm_model"] = llm_client.model
                records.append(record)
                if checkpoint is not None:
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    with open(checkpoint, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def checkpoint_path(out: Path) -> Path:
    return out.with_name(out.stem + ".partial.jsonl")


def session_key(policy_key: str, learner: str, seed: int, gain_scale: float,
                variant: str = "base", prompt_variant: str = "base") -> tuple:
    return (policy_key, learner, int(seed), float(gain_scale), variant, prompt_variant)


def record_key(r: dict[str, Any]) -> tuple:
    """Khóa của một phiên đã lưu; kết quả cũ (trước feedback 2) không có variant → "base"."""
    policy_key = r.get("policy_key") or {"rule_based": "rule"}.get(r["policy"], r["policy"])
    return session_key(policy_key, r["learner"], r["seed"], r.get("gain_scale", 1.0),
                       r.get("variant", "base"), r.get("prompt_variant", "base"))


def load_checkpoint(path: Path) -> dict[tuple, dict[str, Any]]:
    done: dict[tuple, dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done[record_key(r)] = r
    return done


def load_previous_results(paths: list[Path]) -> dict[tuple, dict[str, Any]]:
    """Các phiên trong file kết quả đã hoàn tất (--reuse), để không gọi lại API cho phiên đã có."""
    done: dict[tuple, dict[str, Any]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for r in json.load(f).get("sessions", []):
                r = dict(r)
                r.setdefault("variant", "base")
                r.setdefault("prompt_variant", "base")
                r.setdefault("policy_key", record_key(r)[0])
                done[record_key(r)] = r
    return done


def _print_summary(summary: dict[str, Any], comparisons: list[dict[str, Any]]) -> None:
    header = f"{'policy':<11}{'gain':>14}{'norm.gain':>14}{'#questions':>13}{'gain/turn':>14}{'goal':>7}{'invalid':>9}"
    print(header)
    print("-" * len(header))
    for name, s in summary.items():
        print(f"{name:<11}{_fmt(s['gain']):>14}{_fmt(s['normalized_gain']):>14}{_fmt(s['n_questions'], 1):>13}"
              f"{_fmt(s['gain_per_turn'], 4):>14}{s['goal_reached_rate']:>7.0%}{_fmt(s['invalid_turns'], 1):>9}")
    if comparisons:
        print("\nSo sánh ghép cặp theo (learner, seed) trên gain (Wilcoxon signed-rank):")
        for c in comparisons:
            a, b = c["policies"]
            print(f"  {a} vs {b}: n={c['n_pairs']} chênh lệch TB={c['mean_diff']:+.4f} "
                  f"({a} cao hơn {c['x_better']}, {b} cao hơn {c['y_better']}) p={c['p_value']:.2g} "
                  f"r={c['effect_size']:+.2f}" if c["effect_size"] is not None else
                  f"  {a} vs {b}: n={c['n_pairs']} không có khác biệt")
    print("\nGain theo learner (mean):")
    learners = list(next(iter(summary.values()))["by_learner"]) if summary else []
    print(f"{'learner':<16}" + "".join(f"{n:>12}" for n in summary))
    for learner in learners:
        row = "".join(f"{summary[n]['by_learner'].get(learner, {}).get('mean') or 0:>12.3f}" for n in summary)
        print(f"{learner:<16}{row}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6: thí nghiệm học với learner mô phỏng.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--policies", help="Ghi đè config, ví dụ random,rule,llm")
    parser.add_argument("--repeats", type=int, help="Số seed cho mỗi cặp policy × learner")
    parser.add_argument("--llm-repeats", type=int, help="Số seed riêng cho LLM (mặc định theo config, để giảm chi phí)")
    parser.add_argument("--max-steps", type=int, help="Ngân sách lượt mỗi phiên")
    parser.add_argument("--learners", help="Chỉ chạy các learner id này (cách nhau bởi dấu phẩy)")
    parser.add_argument("--gain-scales", help="Phân tích độ nhạy: nhân hệ số học, ví dụ 0.5,1,2")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--log-dir", type=Path, help="Ghi log JSONL từng phiên vào thư mục này")
    parser.add_argument("--resume", action="store_true",
                        help="Dùng lại các phiên đã xong trong <out>.partial.jsonl (sau khi bị dừng vì quota/mạng)")
    parser.add_argument("--reuse", type=Path, nargs="+", default=[],
                        help="Dùng lại các phiên đã có trong file kết quả cũ (ví dụ results/learning_experiment_final.json)")
    parser.add_argument("--variant", default="base",
                        help=f"Biến thể giả định learner: {', '.join(LEARNER_VARIANTS)} hoặc tên tự đặt kèm --field-scales")
    parser.add_argument("--field-scales", help="Nhân riêng từng hệ số học, ví dụ explain_gain=0.5,hint_gain=0.5")
    parser.add_argument("--prompt-variant", default="base", choices=PROMPT_VARIANTS,
                        help="Biến thể prompt của LLM (base = prompt chính; coverage = thí nghiệm khám phá)")
    args = parser.parse_args(argv)
    if args.field_scales:
        if args.variant in LEARNER_VARIANTS:
            raise SystemExit("Với --field-scales, đặt --variant là một tên mới (không trùng biến thể có sẵn).")
        field_scales = parse_field_scales(args.field_scales)
    elif args.variant in LEARNER_VARIANTS:
        field_scales = LEARNER_VARIANTS[args.variant]
    else:
        raise SystemExit(f"Unknown --variant {args.variant!r}; choose from {', '.join(LEARNER_VARIANTS)} "
                         "or pass --field-scales")

    config = load_config(args.config)
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    policies = [p.strip() for p in (args.policies or ",".join(config.get("policies", ["random", "rule"]))).split(",")
                if p.strip()]
    for name in policies:
        if name not in POLICY_NAMES:
            raise SystemExit(f"Unknown policy {name!r}; choose from {', '.join(POLICY_NAMES)}")
    repeats = args.repeats if args.repeats is not None else int(config.get("repeats", 10))
    llm_repeats = args.llm_repeats if args.llm_repeats is not None else int(config.get("llm_repeats", repeats))
    scales = ([float(x) for x in args.gain_scales.split(",") if x.strip()] if args.gain_scales
              else [float(x) for x in config.get("gain_scales", [1.0])])

    question_bank = QuestionBank()
    profiles = load_profiles(PROJECT_ROOT / config.get("learners_path", "data/simulated_learners.json"),
                             question_bank.concept_graph)
    if args.learners:
        wanted = {x.strip() for x in args.learners.split(",")}
        profiles = [p for p in profiles if p.id in wanted]
        if not profiles:
            raise SystemExit(f"No learner matches {sorted(wanted)}")

    llm_client = None
    if "llm" in policies:
        load_env_file(PROJECT_ROOT / ".env")
        llm_client = OpenAICompatibleClient.from_env()

    ckpt = checkpoint_path(args.out)
    done = load_previous_results(args.reuse) if args.reuse else {}
    if args.reuse:
        print(f"--reuse: có sẵn {len(done)} phiên từ {', '.join(str(p) for p in args.reuse)}")
    done.update(load_checkpoint(ckpt) if args.resume else {})
    if args.resume:
        print(f"--resume: tổng cộng {len(done)} phiên đã có (gồm {ckpt.name})")
    elif ckpt.exists():
        ckpt.unlink()  # lượt chạy mới: bỏ tiến độ cũ
    previous = {r.get("llm_model") for r in done.values() if r.get("llm_model")}
    current = getattr(llm_client, "model", None)
    if current and previous and previous != {current}:
        raise SystemExit(f"Phiên LLM có sẵn (--resume/--reuse) được chạy với model {sorted(previous)}, nhưng .env "
                         f"đang là {current!r}. Đổi lại LLM_MODEL cho khớp, hoặc bỏ --resume/--reuse.")

    results: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    try:
        for scale in scales:
            records = run_experiment(policies, profiles, question_bank, config, repeats, llm_repeats,
                                     scale, llm_client, args.log_dir, done=done, checkpoint=ckpt,
                                     variant=args.variant, field_scales=field_scales,
                                     prompt_variant=args.prompt_variant)
            all_records += records
            results[f"{scale:g}"] = {"summary": summarize(records), "comparisons": compare_sessions(records)}
    except PolicyUnavailableError as exc:
        saved = len(load_checkpoint(ckpt))
        print(f"\nDừng vì không gọi được LLM: {exc}\n"
              f"Đã lưu {saved} phiên hoàn chỉnh vào {ckpt.name}. Khi quota được làm mới hoặc mạng ổn định, "
              f"chạy lại ĐÚNG lệnh vừa rồi và thêm --resume.", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base = results.get("1") or next(iter(results.values()))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": {**config, "policies": policies, "repeats": repeats, "llm_repeats": llm_repeats,
                              "gain_scales": scales, "variant": args.variant, "field_scales": field_scales,
                              "prompt_variant": args.prompt_variant,
                              "llm_model": getattr(llm_client, "model", None)},
                   "summary": base["summary"], "comparisons": base["comparisons"],
                   "by_gain_scale": results, "sessions": all_records}, f, ensure_ascii=False, indent=2)

    try:
        ckpt.unlink()  # đã ghi kết quả đầy đủ, không cần tiến độ tạm nữa
    except OSError:
        pass
    try:
        shown = args.out.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        shown = args.out
    print(f"{len(all_records)} phiên | policy: {', '.join(policies)} | {len(profiles)} learner | "
          f"seed: {repeats} (LLM: {min(repeats, llm_repeats)}) | max_steps={config.get('max_steps', 60)} | "
          f"kết quả: {shown}")
    print("Lưu ý: kết quả trên learner MÔ PHỎNG, phụ thuộc giả định trong evaluation/simulated_learner.py.")
    if args.variant != "base" or args.prompt_variant != "base":
        print(f"Biến thể: learner={args.variant} {field_scales or ''} | prompt LLM={args.prompt_variant}")
    for scale, res in results.items():
        title = "Mặc định" if scale == "1" else f"Độ nhạy: hệ số học × {scale}"
        print(f"\n=== {title} ===")
        _print_summary(res["summary"], res["comparisons"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
