# RAG Benchmark Report

## Primary Metrics

Recall@K · MRR · Keyword Coverage · Citation Accuracy

| config | Recall | MRR | Keyword | Citation | Latency |
| --- | --- | --- | --- | --- | --- |
| parent_child p2000/c500 k5 | 0.80 | 0.65 | 0.72 | n/a | 4.7s |
| recursive s800/o100 k5 | 1.00 | 0.62 | 0.50 | n/a | 3.1s |
| semantic t0.8 k5 | 0.60 | 0.60 | 0.38 | n/a | 2.5s |
| recursive s800/o100 k10 | 1.00 | 0.62 | 0.70 | n/a | 3.6s |
| recursive s800/o100 k3 | 0.80 | 0.57 | 0.57 | n/a | 2.9s |
| recursive s800/o100 k5 | 1.00 | 0.62 | 0.50 | n/a | 3.0s |
| recursive s800/o100 k8 | 1.00 | 0.62 | 0.72 | n/a | 3.6s |
| recursive s800/o100 k5 | 1.00 | 0.62 | 0.65 | n/a | 3.1s |
| recursive s800/o100 k5 | 1.00 | 0.62 | 0.50 | n/a | 3.2s |
| recursive s800/o100 k5 | 1.00 | 0.62 | 0.50 | n/a | 2.9s |

## Secondary Metrics

| config | Latency | Answer length |
| --- | --- | --- |
| parent_child p2000/c500 k5 | 4.7s | 960.20 |
| recursive s800/o100 k5 | 3.1s | 648.80 |
| semantic t0.8 k5 | 2.5s | 560.40 |
| recursive s800/o100 k10 | 3.6s | 776.60 |
| recursive s800/o100 k3 | 2.9s | 541.00 |
| recursive s800/o100 k5 | 3.0s | 647.60 |
| recursive s800/o100 k8 | 3.6s | 744.60 |
| recursive s800/o100 k5 | 3.1s | 645.60 |
| recursive s800/o100 k5 | 3.2s | 649.60 |
| recursive s800/o100 k5 | 2.9s | 617.20 |

## Optional LLM Judge

Judge scores (correctness / completeness / groundedness) are **not** used in primary ranking. Enable with `RAG_ENABLE_LLM_JUDGE=true`.

## Recommendations

- **Best by composite score:** `recursive s800/o100 k5` (score=0.503)
- **Best Latency:** `semantic t0.8 k5`

### Best configuration

- chunk: `recursive`
- top_k: `5`
- expand: `False`
- max_context_length: `2000`
- Recall: `1.00`
- MRR: `0.62`
- Latency: `3.1s`

## Next optimization decision

- **检索与关键词覆盖尚可** → 可微调 top_k / context 或开启 Judge 抽查。
