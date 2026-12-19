# Adaptive Learning với LLM Agent

Đồ án nghiên cứu xem một **LLM Agent** có chọn được hoạt động dạy học tiếp theo tốt hơn các chiến
lược truyền thống hay không, khi tất cả cùng nhận **một trạng thái kiến thức của người học như nhau**.

> **Câu hỏi nghiên cứu:** Với cùng learner state và cùng tập action sư phạm, policy dựa trên LLM có
> chọn action tiếp theo tốt hơn chiến lược ngẫu nhiên và chiến lược luật (rule-based) hay không?

Domain là **lập trình Python nhập môn**: 14 concept nối với nhau bằng đồ thị tiên quyết, và 70 câu
trắc nghiệm (5 câu mỗi concept). Để so sánh công bằng, mọi thành phần đều giữ cố định (question
bank, student model, tập action) và chỉ thay **policy ra quyết định**:

| Policy | Cách chọn action |
| :--- | :--- |
| **Random** | Chọn ngẫu nhiên một action hợp lệ |
| **Rule-based** | Luật theo ngưỡng mastery và quan hệ tiên quyết |
| **LLM Agent** | LLM đọc trạng thái người học và chọn một action trong danh sách |

Mỗi lượt học, hệ thống tạo danh sách action hợp lệ (hỏi một câu ở độ khó nào đó, gợi ý, giải
thích, ôn concept tiên quyết, hoặc chuyển concept mới), policy chọn **một** action, rồi Python thực
thi: lấy câu hỏi từ question bank, chấm bằng đáp án có sẵn và cập nhật mastery. LLM chỉ **ra quyết
định**, không tạo câu hỏi, không chấm điểm và không cập nhật mastery.

Hệ thống được đánh giá theo hai cách:

1. **Chất lượng quyết định:** cả 3 policy cùng ra quyết định trên 40 tình huống mô phỏng, sau đó so
   với lựa chọn của người gán nhãn.
2. **Hiệu quả học:** cho mỗi policy dạy các learner mô phỏng rồi so sánh mức tiến bộ (learning gain).

---

## Cài đặt

Cần **Python 3.10 trở lên**. Dự án chỉ dùng thư viện chuẩn, không phải cài thêm package nào.

```bash
git clone https://github.com/nguyenTraMy-dasick/adaptive-learning-llm-agent.git
cd adaptive-learning-llm-agent
```

Mọi lệnh bên dưới chạy từ thư mục gốc của repo. Trên Windows dùng `python`; trên macOS/Linux có
thể cần `python3`.

---

## Hướng dẫn chạy

### 1. Kiểm tra mọi thứ hoạt động

```bash
python -m unittest discover -s tests
python scripts/validate_question_bank.py --strict
```

Kết quả mong đợi: tất cả test `OK` và validator in `PASSED`. Sau khi sửa question bank, luôn chạy lại
lệnh thứ hai.

### 2. Xem thử một phiên học

```bash
python scripts/run_demo.py                                   # rule-based dạy learner mô phỏng "novice"
python scripts/run_demo.py --policy random --learner weak_functions --steps 25
python scripts/run_demo.py --policy rule --interactive       # tự trả lời câu hỏi trong terminal
```

Mỗi dòng là một lượt: action được chọn, câu hỏi, đúng/sai, mastery mới và lý do chọn. Các learner
mô phỏng có sẵn: `novice`, `knows_basics`, `weak_functions`, `fast_learner`, `slow_learner`,
`near_mastery`.

### 3. Cấu hình LLM

1. Tạo file `.env` từ file mẫu:

   ```bash
   copy .env.example .env          # Windows (cmd);  PowerShell: Copy-Item .env.example .env
   cp .env.example .env            # macOS/Linux
   ```

2. Điền thông tin vào `.env`. Ví dụ với Gemini (lấy API key miễn phí ở Google AI Studio):

   ```env
   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
   LLM_API_KEY=<API key của bạn>
   LLM_MODEL=gemini-3.5-flash-lite
   LLM_REQUESTS_PER_MINUTE=10
   ```

   - **`LLM_MODEL`:** nhóm dùng **Gemini Flash-Lite** vì free tier cho khoảng 500 request/ngày
     (Gemini Flash chỉ khoảng 20 request/ngày, không đủ để chạy thí nghiệm). Chép đúng tên model
     trong Google AI Studio, vì tên model thay đổi thường xuyên. **Dùng một model cho mọi lần chạy.**
   - **`LLM_REQUESTS_PER_MINUTE`:** đặt bằng hoặc thấp hơn giới hạn của tài khoản (xem trang
     *Rate limit* trong AI Studio). Client tự giãn cách các request; nếu vẫn bị giới hạn, client tự
     chờ rồi thử lại.
   - Có thể dùng nhà cung cấp khác hỗ trợ API kiểu OpenAI Chat Completions (OpenAI, server local như
     Ollama...) bằng cách đổi `LLM_BASE_URL` và `LLM_MODEL`.
   - File `.env` nằm trong `.gitignore`. **Không dán API key vào code hay vào chat.**

3. Chạy thử một phiên ngắn để kiểm tra kết nối và định dạng trả lời của model:

   ```bash
   python scripts/run_demo.py --policy llm --steps 10
   ```

Nếu không gọi được API (sai key, hết quota, mất mạng), chương trình dừng lại và báo lỗi. Những lần
lỗi như vậy **không** bị tính là LLM chọn sai.

### 4. Đánh giá chất lượng quyết định

Bộ 40 tình huống nằm ở `evaluation/decision_scenarios.json`. Hướng dẫn gán nhãn chi tiết ở
`evaluation/decision_rubric.md`. **Phải gán nhãn xong rồi mới chạy LLM.**

**Bước 1 — gán nhãn** (ít nhất 2 người, gán độc lập, không xem quyết định của policy nào). Tên sau
`--annotator` là mã người gán, dùng làm tên file (ví dụ `A1`, `A2`):

```bash
python evaluation/annotation.py export --annotator A1
python evaluation/annotation.py export --annotator A2
```

Mỗi người điền file `evaluation/annotations/<mã>.csv` của mình: cột `preferred` ghi số thứ tự action
nên chọn, cột `acceptable` ghi các action chấp nhận được. File `<mã>.md` cùng thư mục là bản dễ đọc.
Điền xong thì nhập nhãn và xem độ đồng thuận giữa hai người:

```bash
python evaluation/annotation.py import --annotator A1 evaluation/annotations/A1.csv
python evaluation/annotation.py import --annotator A2 evaluation/annotations/A2.csv
python evaluation/annotation.py agreement
```

**Bước 2 — chạy đánh giá:**

```bash
python evaluation/run_decision_evaluation.py --policies random,rule,llm --llm-repeats 3 --out results/decision_eval_final.json
```

LLM chạy 3 lần mỗi tình huống (khoảng 117 request; tình huống chỉ có một action thì không cần gọi
API). Nếu bị dừng vì hết quota hoặc mất mạng, chạy lại **đúng lệnh đó** và thêm `--resume`: các
quyết định đã có được giữ lại. Kết quả gồm: tỉ lệ quyết định trùng với nhãn
(chỉ số chính là `acceptable_agreement`), độ ổn định của LLM giữa các lần chạy, phân bố loại action,
các lỗi sư phạm dễ nhận ra (chuyển concept quá sớm, câu quá khó...) và kiểm định Wilcoxon giữa các
policy.

### 5. Thí nghiệm học với learner mô phỏng

```bash
python evaluation/run_learning_experiment.py                         # random và rule-based
python evaluation/run_learning_experiment.py --gain-scales 0.5,1,2   # kiểm tra độ nhạy
python evaluation/run_learning_experiment.py --policies random,rule,llm --llm-repeats 3 --out results/learning_experiment_final.json
```

- Mỗi phiên là một policy dạy một learner mô phỏng trong 60 lượt. Learner có "kiến thức thật" mà
  policy không nhìn thấy; điểm trước và sau phiên được tính trên kiến thức đó.
- Các policy được so sánh bằng kiểm định Wilcoxon ghép cặp.
- Lệnh có LLM cần khoảng 1.060 request (59 lượt cần quyết định × 6 learner × 3 seed), vượt quota
  một ngày của free tier. Khi bị dừng, chương trình giữ lại các phiên đã xong; sau khi quota được
  làm mới (khoảng 14–15h giờ Việt Nam) chạy lại **đúng lệnh đó** và thêm `--resume` để làm tiếp.
  Không đổi `LLM_MODEL` giữa các lần chạy tiếp; chương trình sẽ báo lỗi nếu model khác.

### 6. Phân tích bổ sung sau feedback 2

```bash
python evaluation/analyze_decisions.py   # Phase 5: phân tích lỗi, REVIEW_PREREQUISITE (không cần API)
python evaluation/analyze_learning.py    # Phase 6: số concept được dạy, độ sâu, phân bố action (không cần API)
```

`run_learning_experiment.py` có thêm: `--variant high_support_value|practice_over_explain` (đổi giả định
của learner mô phỏng), `--reuse <file kết quả cũ>` (không chạy lại phiên đã có) và
`--prompt-variant coverage` (thí nghiệm khám phá với prompt khác; prompt chính không đổi). Các lần chạy
LLM cần làm và số request ước tính: `docs/RUN_GUIDE_FEEDBACK2.md`.

### 7. Kết quả

Kết quả được ghi vào thư mục `results/` dưới dạng JSON. Mỗi lần chạy sẽ ghi đè file cũ, nên với
các lượt chạy chính thức hãy đặt tên riêng bằng `--out` như các ví dụ trên. Thêm
`--log-dir results/sessions` để lưu log từng lượt của mỗi phiên (gồm cả prompt và câu trả lời thô
của LLM).

Các tham số thí nghiệm (số seed, số lượt, ngưỡng của rule-based, learning rate của student model...)
nằm trong `configs/experiment_config.json`.

---

## Cấu trúc thư mục

```text
src/adaptive_learning/   Mã nguồn chính: dữ liệu, student model, executor, engine, ba policy
evaluation/              Đánh giá quyết định, thí nghiệm học, learner mô phỏng, công cụ gán nhãn
scripts/                 Demo một phiên học, kiểm tra question bank
data/                    Question bank (CSV), đồ thị tiên quyết, hồ sơ learner mô phỏng
configs/                 Cấu hình thí nghiệm
tests/                   Unit test và test tích hợp
results/                 Kết quả sinh ra khi chạy
docs/                    Phân công và báo cáo của từng thành viên
project/                 Đề cương (project_0) và báo cáo tiến độ (project_1)
```

## Tài liệu

- `project/project_0.md`: đề xuất đề tài và lộ trình; `project/project_1.md`: báo cáo tiến độ.
- `docs/TEAM_TASKS.md`: phân công, các quyết định đã chốt và còn mở.
- `docs/RUN_GUIDE_FEEDBACK2.md`: các lần chạy bổ sung sau feedback 2 của mentor.
- `docs/TEAM_MEMBER_1.md`, `docs/TEAM_MEMBER_2.md`, `docs/TEAM_MEMBER_3.md`: chi tiết phần việc của
  từng thành viên.
- `evaluation/decision_rubric.md`: quy trình và tiêu chí gán nhãn.
