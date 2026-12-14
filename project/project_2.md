# Project 2 — Kết quả thí nghiệm và tình trạng hệ thống

*Cập nhật 14/12/2026, theo code mới nhất trên nhánh `main`.*

## 1. Tình trạng code

- **Test:** `python -m unittest discover -s tests` cho kết quả 150/150 test OK.
- **Question bank:** `validate_question_bank.py --strict` báo PASSED, không có cảnh báo.
- **Demo:** `run_demo.py` chạy bình thường với policy rule-based.
- **Tái lập kết quả:** chạy lại random và rule-based cho ra đúng các số đã lưu trong `results/decision_eval_final.json` và `results/learning_experiment_final.json`. Điểm của LLM khi tính lại theo nhãn hiện tại cũng không lệch (0/120 bản ghi).
- **LLM:** Gemini Flash-Lite (`gemini-3.5-flash-lite`), temperature 0, tắt `fallback_to_rule`. Ở Phase 5 có 120/120 quyết định hợp lệ và không có lần nào phải dùng fallback.

## 2. Phase 5: chất lượng quyết định

Dùng 40 scenario, mỗi scenario được hai người gán nhãn độc lập (A1, A2). Hai người đồng ý ở 78% scenario, Cohen's kappa (theo action) = 0,77. Random chạy 20 lần, LLM chạy 3 lần cho mỗi scenario.

| Policy | Exact | **Acceptable** | Đúng loại action | Độ ổn định |
| :--- | :---: | :---: | :---: | :---: |
| Random | 0,12 | 0,21 | 0,21 | 0,26 |
| Rule-based | 0,64 | 0,79 | 0,69 | — |
| LLM Agent | 0,56 | **0,82** | 0,72 | 0,93 |

- Rule-based và LLM đều tốt hơn random rất rõ (Wilcoxon, p < 1e-6).
- **Rule-based và LLM không khác nhau có ý nghĩa thống kê** (acceptable: p = 0,64; exact: p = 0,45).
- LLM không mắc lỗi nào trong số các lỗi được tự động gắn cờ (chuyển concept quá sớm, câu quá khó...). Random chuyển concept quá sớm ở 21% quyết định.
- Phân bố action của LLM là ASK 35%, HINT 35%, EXPLAIN 20%, ADVANCE 10%. **LLM không chọn REVIEW_PREREQUISITE lần nào**, trong khi rule-based chọn action này ở 12,5% scenario.
- Có 9 scenario mà cả 3 lần chạy LLM đều chọn action không được chấp nhận (S06, S07, S11, S14, S17, S26, S29, S37, S39). Nên phân tích kỹ nhóm này.

## 3. Phase 6: thí nghiệm học với learner mô phỏng

Có 6 learner mô phỏng, mỗi phiên 60 lượt. Random và rule-based chạy 10 seed, LLM chạy 3 seed. Các policy được so sánh bằng Wilcoxon ghép cặp theo (learner, seed).

| Policy | Gain (TB ± SD) | Normalized gain | Số câu hỏi / phiên | Số lần ADVANCE / phiên | n |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random | 0,064 ± 0,031 | 0,108 | 14,8 | 28,7 | 60 |
| Rule-based | **0,100 ± 0,050** | **0,168** | 31,9 | 13,6 | 60 |
| LLM Agent | 0,059 ± 0,039 | 0,099 | 12,7 | 4,2 | 18 |

- Rule-based tốt hơn LLM ở 16/18 cặp (p = 5,3e-5).
- LLM không khác random (p = 0,97).
- Không phiên nào đạt mục tiêu mastery 0,85 trên toàn bộ concept trong 60 lượt.
- Phân tích độ nhạy (hệ số học × 0,5 / × 1 / × 2) chỉ mới chạy cho random và rule-based. Ở cả ba mức, rule-based đều hơn random.

## 4. Nhận xét

- **Mỗi quyết định riêng lẻ của LLM đều hợp lý, nhưng chuỗi quyết định thì không hiệu quả.** Nhìn từng tình huống một, LLM ngang rule-based. Khi phải dạy liên tục, LLM dùng EXPLAIN và HINT ở khoảng 68% số lượt và gần như không chuyển concept (4,2 lần ADVANCE mỗi phiên). Vì vậy learner chỉ học sâu được vài concept đầu, và gain tính trên 14 concept bị thấp.
- Điều này gợi ý rằng đánh giá từng quyết định (Phase 5) chưa đủ để kết luận về một policy chạy nhiều bước. Đây là một kết quả có giá trị cho câu hỏi nghiên cứu, dù là kết quả negative.
- Kết quả Phase 6 phụ thuộc vào learner mô phỏng do nhóm tự đặt tham số (ví dụ `explain_gain` = 0,15, cao hơn `practice_gain` = 0,10). Vì vậy chỉ nên xem đây là bằng chứng trên mô phỏng.

