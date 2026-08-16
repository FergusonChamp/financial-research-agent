# Infrastructure note

Qdrant/Docker was unavailable during Phase 20 execution.
Results are **offline smoke** (`run_mode=offline_smoke_qdrant_unavailable`),
not live RAG metrics.

Re-run when Qdrant is up:

```bash
docker compose up -d qdrant
python scripts/run_rag_benchmark.py --stage all --clean-results
```
