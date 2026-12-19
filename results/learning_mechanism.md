# Phân tích cơ chế Phase 6 (sinh tự động bởi evaluation/analyze_learning.py)

Curriculum có 14 concept. Kết quả trên learner mô phỏng.

## Điều kiện x1

| Policy | n | Gain | Concept được dạy | Độ sâu (Δk TB) | Gain từ concept được dạy | Concept k≥0.6 | ASK | HINT | EXPLAIN | REVIEW | ADVANCE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 60 | 0.064 | 9.0 | 0.177 | 0.062 | 4.8 | 25% | 7% | 9% | 11% | 48% |
| rule_based | 60 | 0.100 | 7.0 | 0.319 | 0.098 | 6.0 | 53% | 1% | 10% | 13% | 23% |
| llm | 18 | 0.059 | 3.0 | 0.505 | 0.056 | 5.4 | 21% | 31% | 38% | 3% | 7% |

Wilcoxon ghép cặp theo (learner, seed) trên gain:

- random vs rule_based: n=60, chênh lệch TB=-0.0367 (random cao hơn 1, rule_based cao hơn 59), p=5.2e-18
- random vs llm: n=18, chênh lệch TB=+0.0036 (random cao hơn 9, llm cao hơn 9), p=0.97
- rule_based vs llm: n=18, chênh lệch TB=+0.0338 (rule_based cao hơn 16, llm cao hơn 2), p=5.3e-05
