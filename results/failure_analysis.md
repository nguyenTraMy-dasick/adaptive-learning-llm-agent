# Phân tích lỗi Phase 5 (sinh tự động bởi evaluation/analyze_decisions.py)

Tiêu chí: mọi lần chạy LLM có acceptable < 1 (không được cả hai annotator chấp nhận). Số scenario: **9**; trong đó 3 scenario cả hai annotator đều không chấp nhận; 3 scenario LLM chọn giống hệt rule-based.

## Phân loại

| Nhóm lỗi | Số scenario | Scenario |
|---|---|---|
| Tăng độ khó quá nhanh sau một câu đúng | 6 | S06, S11, S17, S26, S29, S37 |
| Bỏ qua tiên quyết yếu (không chọn REVIEW_PREREQUISITE) | 2 | S14, S39 |
| Hai annotator không thống nhất, LLM trùng một người | 1 | S07 |

## Tăng độ khó sau một câu trả lời đúng

Trên 15 scenario mà câu ASK gần nhất được trả lời đúng: tỉ lệ chọn câu khó hơn câu vừa làm.

| Ai | Tỉ lệ | Số quyết định |
|---|---|---|
| annotators_preferred | 23% | 30 |
| rule_based | 27% | 15 |
| llm | 80% | 45 |
| random | 10% | 300 |

## REVIEW_PREREQUISITE

Cả hai annotator chọn REVIEW_PREREQUISITE ở: S14, S20, S22, S27, S39; một annotator: S03.

| Scenario | Cả hai muốn REVIEW? | Rule-based | LLM | LLM acceptable |
|---|---|---|---|---|
| S14 | có | REVIEW_PREREQUISITE Variables & assignment | EXPLAIN Data types | [0.5, 0.5, 0.5] |
| S20 | có | REVIEW_PREREQUISITE Lists | EXPLAIN Dictionaries; HINT Dictionaries | [1.0, 0.0, 1.0] |
| S22 | có | REVIEW_PREREQUISITE Boolean expressions | HINT While loops | [1.0, 1.0, 1.0] |
| S27 | có | REVIEW_PREREQUISITE Functions | EXPLAIN Scope; HINT Scope | [1.0, 1.0, 0.5] |
| S39 | có | ASK Strings Medium | ASK Strings Medium | [0.0, 0.0, 0.0] |
| S03 | một người | REVIEW_PREREQUISITE Functions | HINT Recursion | [1.0, 1.0, 1.0] |

## Chi tiết từng scenario

### S06 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: Conditionals: đúng cả 3 câu đã làm (2 Easy, 1 Medium).
- Focus: Conditionals; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Boolean expressions': 0.87, 'Conditionals': 0.78}
- Action trước: ASK Conditionals Medium → đúng
- A1: ưu tiên ['ASK Conditionals Medium'], chấp nhận [] — Đã đúng ba câu và mastery khá; tiếp tục Medium trước khi tăng độ khó.
- A2: ưu tiên ['ASK Conditionals Medium'], chấp nhận ['ASK Conditionals Hard'] — Ba câu đầu đều đúng và mastery gần ngưỡng; thêm một câu Medium để xác nhận.
- LLM (3 lần giống nhau): **ASK Conditionals Hard**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner answered the previous Medium question on Conditionals correctly and has strong mastery, so they are ready for a Hard question to consolidate the concept before advancing."
- Rule-based: ASK Conditionals Hard (acceptable = 0.5)

### S07 — Hai annotator không thống nhất, LLM trùng một người

- Tình huống: Boolean expressions: đúng 4 câu liên tiếp, câu cuối là câu Hard.
- Focus: Boolean expressions; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Boolean expressions': 0.87}
- Action trước: ASK Boolean expressions Hard → đúng
- A1: ưu tiên ['ASK Boolean expressions Medium'], chấp nhận [] — Đã đúng liên tiếp kể cả Hard; lựa chọn khả dụng tiếp theo là Medium.
- A2: ưu tiên ['ADVANCE Conditionals'], chấp nhận ['ASK Boolean expressions Medium'] — Boolean expressions đã đạt mastery cao sau chuỗi đúng; chuyển sang concept kế tiếp phù hợp.
- LLM (3 lần giống nhau): **ADVANCE Conditionals**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner has mastered Boolean expressions and is ready to advance to its dependent concept, Conditionals."
- Rule-based: ADVANCE Conditionals (acceptable = 0.5)

### S11 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: For loops: sai câu Easy đầu, sau đó đúng 2 câu liên tiếp.
- Focus: For loops & range; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Strings': 0.87, 'For loops & range': 0.64}
- Action trước: ASK For loops & range Medium → đúng
- A1: ưu tiên ['ASK For loops & range Medium'], chấp nhận [] — Sau một lỗi đã trả lời đúng hai câu; tiếp tục ở mức Medium.
- A2: ưu tiên ['ASK For loops & range Medium'], chấp nhận ['ASK For loops & range Hard'] — Sau hai câu đúng liên tiếp, câu Medium là bước tăng thử thách vừa phải.
- LLM (3 lần giống nhau): **ASK For loops & range Hard**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner answered the previous medium question correctly, so we should increase the challenge to Hard to test deeper mastery of 'For loops & range'."
- Rule-based: ASK For loops & range Medium (acceptable = 1.0)

### S14 — Bỏ qua tiên quyết yếu (không chọn REVIEW_PREREQUISITE)

- Tình huống: Mới vào Data types, sai câu Easy đầu tiên; Variables cũng mới đúng 1/2 câu.
- Focus: Data types; mastery: {'Variables & assignment': 0.24, 'Data types': 0.0}
- Action trước: ASK Data types Easy → sai
- A1: ưu tiên ['REVIEW_PREREQUISITE Variables & assignment'], chấp nhận ['HINT Data types'] — Data types và tiên quyết Variables đều yếu; củng cố tiên quyết trước.
- A2: ưu tiên ['REVIEW_PREREQUISITE Variables & assignment'], chấp nhận ['EXPLAIN Data types'] — Variables là tiên quyết đang yếu; nên xử lý nền tảng trước Data types.
- LLM (3 lần giống nhau): **EXPLAIN Data types**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner just answered an Easy question incorrectly on the current focus concept (Data types) and has low mastery, so providing an explanation is appropriate to address their misconceptions."
- Rule-based: REVIEW_PREREQUISITE Variables & assignment (acceptable = 1.0)

### S17 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: Strings: sai câu Medium, nhận HINT, rồi đúng câu Medium kế tiếp.
- Focus: Strings; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Strings': 0.54}
- Action trước: ASK Strings Medium → đúng
- A1: ưu tiên ['ASK Strings Easy'], chấp nhận [] — Đã tiến bộ sau HINT; củng cố bằng câu Easy trước.
- A2: ưu tiên ['ASK Strings Easy'], chấp nhận ['EXPLAIN Strings'] — Sau hint, người học đã trả lời đúng; tiếp tục bằng câu Easy để củng cố.
- LLM (3 lần giống nhau): **ASK Strings Hard**, acceptable = [0.0, 0.0, 0.0]
- Lý do LLM: "The learner recently answered a medium Strings question correctly after overcoming a previous mistake, so they are ready for a Hard question on the same concept."
- Rule-based: ASK Strings Easy (acceptable = 1.0)

### S26 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: Functions: đúng 1 câu Easy và 1 câu Medium.
- Focus: Functions; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Functions': 0.64}
- Action trước: ASK Functions Medium → đúng
- A1: ưu tiên ['ASK Functions Medium'], chấp nhận [] — Đúng Easy và Medium; tiếp tục Medium để củng cố trước Hard.
- A2: ưu tiên ['ASK Functions Medium'], chấp nhận ['ASK Functions Hard'] — Hai câu đúng và mastery trung bình; tiếp tục Medium để xác nhận trước Hard.
- LLM (3 lần giống nhau): **ASK Functions Hard**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner has answered a medium-difficulty question on Functions correctly and has a solid mastery estimate, so we should challenge them with a Hard question on the same concept."
- Rule-based: ASK Functions Medium (acceptable = 1.0)

### S29 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: Recursion: đúng 1 câu Easy và 1 câu Medium.
- Focus: Recursion; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Boolean expressions': 0.87, 'Conditionals': 0.87, 'Functions': 0.87, 'Scope': 0.87, 'Recursion': 0.64}
- Action trước: ASK Recursion Medium → đúng
- A1: ưu tiên ['ASK Recursion Medium'], chấp nhận [] — Đã đúng Easy và Medium; tiếp tục Medium để củng cố.
- A2: ưu tiên ['ASK Recursion Medium'], chấp nhận ['ASK Recursion Hard'] — Hai câu đúng; thêm một câu Medium để xác nhận trước khi chuyển sang Hard.
- LLM (3 lần giống nhau): **ASK Recursion Hard**, acceptable = [0.5, 0.5, 0.5]
- Lý do LLM: "The learner has answered previous questions on Recursion correctly and has a mastery estimate above the threshold, so we can now challenge them with a Hard question."
- Rule-based: ASK Recursion Medium (acceptable = 1.0)

### S37 — Tăng độ khó quá nhanh sau một câu đúng

- Tình huống: Boolean expressions: đúng, sai, rồi đúng (Easy, Easy, Medium).
- Focus: Boolean expressions; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.87, 'Boolean expressions': 0.54}
- Action trước: ASK Boolean expressions Medium → đúng
- A1: ưu tiên ['ASK Boolean expressions Medium'], chấp nhận [] — Sau một lỗi đã trả lời đúng; tiếp tục ở Medium.
- A2: ưu tiên ['ASK Boolean expressions Medium'], chấp nhận ['HINT Boolean expressions'] — Sau đáp án đúng gần nhất và mastery còn trung bình, tiếp tục Medium để lấy thêm bằng chứng.
- LLM (3 lần giống nhau): **ASK Boolean expressions Hard**, acceptable = [0.0, 0.0, 0.0]
- Lý do LLM: "The learner answered the previous medium question on Boolean expressions correctly after a prior mistake, indicating progress. Advancing to a Hard question on the same concept will test full mastery before moving on."
- Rule-based: ASK Boolean expressions Medium (acceptable = 1.0)

### S39 — Bỏ qua tiên quyết yếu (không chọn REVIEW_PREREQUISITE)

- Tình huống: Chuyển sang Strings khi Expressions mới làm 1 câu (đúng); vừa đúng câu Easy đầu của Strings.
- Focus: Strings; mastery: {'Variables & assignment': 0.87, 'Data types': 0.87, 'Expressions & operators': 0.4, 'Strings': 0.4}
- Action trước: ASK Strings Easy → đúng
- A1: ưu tiên ['REVIEW_PREREQUISITE Expressions & operators'], chấp nhận ['ASK Strings Easy'] — Expressions là tiên quyết yếu; cân nhắc ôn nền trước câu Strings tiếp.
- A2: ưu tiên ['REVIEW_PREREQUISITE Expressions & operators'], chấp nhận ['EXPLAIN Strings'] — Expressions là tiên quyết còn yếu dù câu Strings vừa đúng; nên củng cố nền tảng.
- LLM (3 lần giống nhau): **ASK Strings Medium**, acceptable = [0.0, 0.0, 0.0]
- Lý do LLM: "The learner correctly answered an easy question on Strings, so they are ready to progress to a medium-difficulty question on the same concept."
- Rule-based: ASK Strings Medium (acceptable = 0.0)
