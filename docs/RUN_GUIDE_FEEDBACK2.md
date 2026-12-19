# Hướng dẫn chạy bổ sung sau Feedback 2

Tài liệu này liệt kê các lần chạy cần API (Gemini Flash-Lite) để trả lời feedback 2 của mentor.
Các phân tích **không cần API** đã chạy xong và được commit trong `results/`:

| File | Sinh bởi | Nội dung |
| :--- | :--- | :--- |
| `results/failure_analysis.{json,md}` | `python evaluation/analyze_decisions.py` | Phân tích lỗi Phase 5: 9 scenario LLM sai ổn định, REVIEW_PREREQUISITE |
| `results/learning_mechanism.{json,md}` | `python evaluation/analyze_learning.py` | Phase 6: số concept được dạy, độ sâu, phân bố action, Wilcoxon theo điều kiện |
| `results/baselines_high_support.json` | `run_learning_experiment.py --variant high_support_value` | Random/rule với giả định HINT, EXPLAIN hiệu quả gấp đôi |
| `results/baselines_practice_over_explain.json` | `run_learning_experiment.py --variant practice_over_explain` | Random/rule với giả định luyện tập hiệu quả hơn giải thích |

## Trước khi chạy

1. `git pull`, rồi kiểm tra: `python -m unittest discover -s tests` phải ra `OK`.
2. `.env` giữ **đúng** `LLM_MODEL=gemini-3.5-flash-lite` như các lần chạy trước. Chương trình báo lỗi nếu
   model khác với các phiên LLM có sẵn.
3. Free tier khoảng 500 request/ngày cho mỗi tài khoản. Nếu cả 3 thành viên có API key riêng (tài khoản
   Google riêng), mỗi người có thể chạy **một lệnh khác nhau** song song để xong nhanh hơn. Mỗi lệnh ghi ra
   một file `--out` riêng nên không đụng nhau.
4. Khi bị dừng vì hết quota: chạy lại **đúng lệnh đó** và thêm `--resume`.

## Các lần chạy (theo thứ tự ưu tiên)

Số request là ước lượng (một lượt cần quyết định = một request; khoảng 59 lượt × 6 learner × 3 seed ≈ 1.060
request cho mỗi điều kiện Phase 6).

### 1. Bắt buộc — Chạy lại Phase 5 bằng script hiện tại (~120 request, < 1 ngày)

File `results/decision_eval_final.json` cũ không có trường `llm_model`, nên không chứng minh được model.

```bash
python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 3 --out results/decision_eval_rerun.json
python evaluation/analyze_decisions.py --results results/decision_eval_rerun.json --out results/failure_analysis_rerun
```

Nếu số liệu gần giống bản cũ (acceptable của LLM khoảng 0,82), báo cáo dùng bản mới và ghi một câu là kết
quả tái lập được. Nếu khác nhiều, báo lại để quyết định.

### 2. Bắt buộc — Độ nhạy cho LLM, hệ số học × 0,5 và × 2 (~2.100 request, khoảng 4–5 ngày với 1 key)

Mentor yêu cầu trực tiếp (mục 2.2).

```bash
python evaluation/run_learning_experiment.py --policies random,rule,llm --gain-scales 0.5,2 --out results/learning_experiment_llm_sensitivity.json --log-dir results/sessions
```

Có thể tách thành hai lệnh cho hai người chạy song song:
`--gain-scales 0.5 --out results/learning_experiment_llm_x0.5.json` và
`--gain-scales 2 --out results/learning_experiment_llm_x2.json`.

### 3. Nên chạy — Giả định có lợi cho LLM: HINT/EXPLAIN hiệu quả gấp đôi (~1.060 request, 2–3 ngày)

LLM dùng HINT/EXPLAIN ở khoảng 69% số lượt. Nếu ngay cả khi hai action này hiệu quả gấp đôi mà rule-based
vẫn hơn LLM, kết luận chính bền hơn nhiều. Random/rule đã chạy sẵn: rule-based vẫn hơn random (0,116 so với 0,079).

```bash
python evaluation/run_learning_experiment.py --policies random,rule,llm --variant high_support_value --out results/learning_experiment_high_support.json --log-dir results/sessions
```

### 4. Tùy chọn — Thêm seed cho LLM ở điều kiện chính (~2.500 request)

Dùng lại 18 phiên LLM đã có, chỉ chạy seed 3–9:

```bash
python evaluation/run_learning_experiment.py --policies random,rule,llm --llm-repeats 10 --reuse results/learning_experiment_final.json --out results/learning_experiment_llm10.json --log-dir results/sessions
```

Có thể chạy ít hơn, ví dụ `--llm-repeats 5` (~720 request). Nếu không chạy, báo cáo đã ghi limitation.

### 5. Tùy chọn — Thí nghiệm khám phá: prompt nhấn mạnh mục tiêu phủ curriculum (~1.100 request)

Kiểm tra giả thuyết "prompt chưa nhấn mạnh mục tiêu dài hạn". Prompt chính **không đổi**; biến thể nằm ở
`COVERAGE_ADDENDUM` trong `src/adaptive_learning/policies/llm_policy.py`. Kết quả này chỉ là khám phá, làm
sau khi đã thấy kết quả chính, không thay kết quả chính.

```bash
python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 1 --prompt-variant coverage --out results/decision_eval_prompt_coverage.json
python evaluation/run_learning_experiment.py --policies random,rule,llm --prompt-variant coverage --out results/learning_experiment_prompt_coverage.json --log-dir results/sessions
```

## Sau khi chạy xong

Gộp mọi điều kiện vào một bảng cho báo cáo (phiên trùng giữa các file chỉ tính một lần):

```bash
python evaluation/analyze_learning.py --results results/learning_experiment_final.json results/learning_experiment_llm_sensitivity.json results/learning_experiment_high_support.json
```

Bảng ra ở `results/learning_mechanism.md`. Điền số vào các chỗ đánh dấu `\todo{...}` trong
`report/chapters/05-ket-qua.tex` (bảng độ nhạy) và sửa câu kết luận tương ứng ở chương 5 và 7.
Commit các file `results/*.json` mới. Thư mục `results/sessions/` có thể lớn; commit nếu dung lượng cho phép
(log này cho phép kiểm chứng giả thuyết "tăng độ khó → sai → HINT/EXPLAIN lặp lại").
