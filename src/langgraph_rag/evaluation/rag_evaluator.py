"""RAG 评测业务适配：连接 RAGRunner ↔ EvaluationRunner。"""

from __future__ import annotations

from pathlib import Path

from agent_base.evaluation.dataset import EvaluationDataset, load_dataset
from agent_base.evaluation.report import MetricEvaluationReport
from agent_base.evaluation.runner import EvaluationRunner
from langgraph_rag.runtime.config import RagRuntimeConfig
from langgraph_rag.runtime.factory import create_rag_runner
from langgraph_rag.runtime.rag_runner import RAGRunner


def build_traced_rag_runner(config: RagRuntimeConfig | None = None) -> RAGRunner:
    """强制开启 tracing 的 RAGRunner（评测必需 last_trace）。"""
    cfg = (config or RagRuntimeConfig.from_env()).model_copy(
        update={"trace_enabled": True}
    )
    return create_rag_runner(cfg)


async def run_rag_evaluation(
    dataset_path: str | Path,
    *,
    config: RagRuntimeConfig | None = None,
    k: int = 5,
    runner: RAGRunner | None = None,
) -> MetricEvaluationReport:
    """加载数据集并跑 EvaluationRunner。"""
    dataset: EvaluationDataset = load_dataset(dataset_path)
    rag = runner or build_traced_rag_runner(config)
    eval_runner = EvaluationRunner(dataset, rag, k=k)
    return await eval_runner.evaluate()
