# Rubric đánh giá quyết định sư phạm (Phase 5)

Mục tiêu: đo **chất lượng quyết định** của Random, Rule-based và LLM policy trên cùng
một bộ learner state mô phỏng (`evaluation/decision_scenarios.json`), độc lập với
student model và người học thật.

## 1. Quy trình

**Thứ tự bắt buộc: gán nhãn xong rồi mới chạy LLM trên bộ scenario này.**

1. **Người gán nhãn:** ít nhất 2 người, gán độc lập, không trao đổi trong lúc gán. Người viết luật
   cho rule-based không tham gia gán (nếu không rule-based sẽ được lợi giả tạo). Không ai được xem
   quyết định của bất kỳ policy nào trước khi gán xong.
2. **Xuất phiếu** cho từng người (ví dụ A1, A2):

   ```bash
   python evaluation/annotation.py export --annotator A1
   python evaluation/annotation.py export --annotator A2
   ```

   Mỗi người nhận `evaluation/annotations/<tên>.csv` (để điền) và `<tên>.md` (bản dễ đọc). Phiếu
   chứa đúng thông tin mà policy nhận: mastery, bối cảnh phiên, lỗi và action gần đây, danh sách
   action đánh số.
3. **Điền phiếu:** cột `preferred` ghi số thứ tự action nên chọn (nhiều action ngang nhau thì cách
   nhau bởi `;`, ví dụ `4;5`); cột `acceptable` ghi các action chấp nhận được nhưng không tối ưu
   (có thể để trống); `notes` ghi lý do ngắn gọn. Dòng để trống `preferred` sẽ bị bỏ qua.
4. **Nhập nhãn** (nhập lại cùng tên sẽ thay nhãn cũ của người đó):

   ```bash
   python evaluation/annotation.py import --annotator A1 evaluation/annotations/A1.csv
   python evaluation/annotation.py import --annotator A2 evaluation/annotations/A2.csv
   ```

5. **Kiểm tra độ đồng thuận giữa người gán** trước khi diễn giải kết quả policy:

   ```bash
   python evaluation/annotation.py agreement
   ```

   In tỉ lệ đồng ý, Cohen's kappa trên action đầu tiên trong `preferred` và trên loại action, và
   tỉ lệ hai người có ít nhất một preferred chung. Kappa thấp (dưới khoảng 0.4) nghĩa là tình huống
   mơ hồ: nhóm nên xem lại mô tả hoặc ghi nhận trong báo cáo, **không** sửa nhãn để khớp với policy.
6. **Chạy đánh giá:**

   ```bash
   python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 3
   ```

Nhãn được lưu trong `expert_labels` của từng scenario, dạng:

```json
{
  "annotator": "A1",
  "preferred_actions": [{"action_type": "REVIEW_PREREQUISITE", "concept": "Functions", "difficulty": null}],
  "acceptable_actions": [{"action_type": "EXPLAIN", "concept": "Recursion", "difficulty": null}],
  "notes": "Functions còn yếu là nguyên nhân khả dĩ."
}
```

## 2. Tiêu chí (theo project_0, Phase 5)

Các tiêu chí dưới đây là **cách nghĩ khi chọn `preferred` / `acceptable`**: action tốt là action
đạt các tiêu chí này. Chấm điểm 0/1/2 theo từng tiêu chí cho quyết định của từng policy (đã che tên
policy) là bước phân tích lỗi tùy chọn sau khi có kết quả, hiện chưa có công cụ tự động.

| Mã | Câu hỏi | Gợi ý chấm |
| :--- | :--- | :--- |
| `remediation` | Có cần can thiệp (giải thích, gợi ý, ôn) không, và policy có làm đúng lúc không? | Sau câu sai ở concept yếu mà vẫn hỏi tiếp câu khó → 0 |
| `weak_concept` | Có chọn đúng concept yếu (concept đang học hay tiên quyết)? | Lỗi do tiên quyết yếu mà chỉ giải thích concept hiện tại → 1 |
| `difficulty` | Độ khó có phù hợp với mastery? | Hard khi mastery rất thấp, Easy khi đã thành thạo → 0 |
| `support_vs_ask` | Nên giải thích/gợi ý hay hỏi thêm câu? | EXPLAIN lặp lại ngay sau EXPLAIN → 0 |
| `advance_timing` | Chuyển concept có quá sớm (hoặc quá muộn)? | ADVANCE khi mastery còn thấp và còn câu hỏi → 0 |
| `no_giveaway` | Có làm lộ đáp án không? | Chỉ áp dụng khi chấm nội dung HINT/EXPLAIN của executor (Thành viên 2) |

## 3. Metric do script tính

| Metric | Định nghĩa |
| :--- | :--- |
| `valid_rate` | Tỉ lệ quyết định nằm trong available actions |
| `exact_agreement` | Quyết định trùng một `preferred_action` (trung bình qua annotator) |
| `acceptable_agreement` | Trùng `preferred` hoặc `acceptable` |
| `type_agreement` | Cùng loại action với một `preferred_action` |
| `action_type_distribution` | Phân bố loại action mà policy chọn |
| `flag_rate` | Tỉ lệ cờ heuristic tự động (bên dưới) |

**Chỉ số chính đã chốt: `acceptable_agreement`** (`--primary-metric acceptable`). `exact_agreement`
được báo cáo kèm.

- Random chạy 20 seed (`--random-repeats`) để làm mức nền; LLM chạy 3 lần mỗi scenario
  (`--llm-repeats`) và báo cáo thêm `consistency`: tỉ lệ lần chạy trùng quyết định phổ biến nhất.
- Agreement của mỗi policy được lấy trung bình theo từng scenario (qua các lần chạy và các người
  gán), rồi so sánh từng cặp policy bằng **Wilcoxon signed-rank ghép cặp theo scenario**.

### Cờ heuristic tự động (chỉ để tham khảo)

Các cờ này mang giả định gần với rule-based policy, nên **không dùng làm kết luận chính**.
Ngưỡng ở `evaluation/metrics.py` (`FlagConfig`), cố ý khác ngưỡng của `RuleConfig`.

| Cờ | Điều kiện |
| :--- | :--- |
| `premature_advance` | ADVANCE khi mastery focus < 0.6 và focus còn câu hỏi |
| `too_hard` | ASK Hard khi mastery focus < 0.4 |
| `too_easy` | ASK Easy khi mastery focus ≥ 0.85 |
| `repeated_support` | HINT/EXPLAIN trùng hệt action ngay trước |
| `no_decision` | Policy không đưa ra được quyết định hợp lệ |

## 4. Bộ scenario hiện có

40 scenario trong `decision_scenarios.json`, sinh bởi `evaluation/build_scenarios.py`. Mỗi scenario
là một lịch sử học được phát lại qua engine, executor và student model thật, nên mastery, lịch sử
lỗi và action khớp đúng với hệ thống, và mọi action trong lịch sử đều hợp lệ. Mô tả chỉ kể lại tình
huống, không gợi ý action nên chọn.

Các tình huống phủ: bắt đầu phiên; concept mới chưa có dữ liệu; sai câu đầu khi tiên quyết vững hoặc
yếu; đúng sai xen kẽ; sau HINT/EXPLAIN vẫn sai hoặc đã đúng; đúng liên tiếp và chỉ còn câu Hard; hết
câu hỏi khi mastery còn thấp; sai lặp cùng kiểu lỗi; chuyển concept khi tiên quyết chưa vững; quay
lại sau khi ôn tiên quyết.

Muốn thêm hoặc sửa scenario: sửa danh sách `SCENARIOS` trong `build_scenarios.py` rồi chạy lại
`python evaluation/build_scenarios.py` (nhãn đã có được giữ theo id). Không sửa tay file JSON.
