# Benchmark Ranking

Score = `0.35*recall + 0.25*mrr + 0.20*citation + 0.10*keyword - 0.10*latency_norm`

LLM Judge is **not** included in ranking.

| Rank | Configuration | Score | Recall | MRR | Citation | Keyword | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | recursive s800/o100 k5 | 0.503 | 1.00 | 0.62 | 0.00 | 0.65 | 3106ms |
| 2 | recursive s800/o100 k8 | 0.499 | 1.00 | 0.62 | 0.00 | 0.72 | 3609ms |
| 3 | recursive s800/o100 k10 | 0.498 | 1.00 | 0.62 | 0.00 | 0.70 | 3558ms |
| 4 | recursive s800/o100 k5 | 0.492 | 1.00 | 0.62 | 0.00 | 0.50 | 2921ms |
| 5 | recursive s800/o100 k5 | 0.491 | 1.00 | 0.62 | 0.00 | 0.50 | 2957ms |
| 6 | recursive s800/o100 k5 | 0.489 | 1.00 | 0.62 | 0.00 | 0.50 | 3059ms |
| 7 | recursive s800/o100 k5 | 0.485 | 1.00 | 0.62 | 0.00 | 0.50 | 3245ms |
| 8 | recursive s800/o100 k3 | 0.418 | 0.80 | 0.57 | 0.00 | 0.57 | 2859ms |
| 9 | parent_child p2000/c500 k5 | 0.415 | 0.80 | 0.65 | 0.00 | 0.72 | 4674ms |
| 10 | semantic t0.8 k5 | 0.343 | 0.60 | 0.60 | 0.00 | 0.38 | 2545ms |

## Best configuration

- chunk: `recursive`
- top_k: `5`
- expand_parent_context: `False`
- max_context_length: `2000`
- score: **0.503**
