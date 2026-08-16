"""实验 runner：配置 →（可选）索引 → RAGRunner → metrics → JSON。"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from agent_base.tracing.models import TraceRecord
from langgraph_rag.experiments.config import ExperimentConfig
from langgraph_rag.experiments.dataset_builder import (
    ExperimentCase,
    ExperimentDataset,
    load_experiment_dataset,
)
from langgraph_rag.experiments.index_prep import prepare_index_if_needed
from langgraph_rag.experiments.judge import LLMJudge, llm_judge_enabled
from langgraph_rag.experiments.metrics import aggregate_metrics, compute_case_metrics
from langgraph_rag.runtime.config import RagRuntimeConfig
from langgraph_rag.runtime.factory import create_rag_runner
from langgraph_rag.runtime.rag_runner import RAGRunner

RunnerFactory = Callable[[RagRuntimeConfig], RAGRunner]


def experiment_to_runtime_config(
    config: ExperimentConfig,
    *,
    base: RagRuntimeConfig | None = None,
) -> RagRuntimeConfig:
    """将实验配置映射到 RagRuntimeConfig（强制开启 trace）。"""
    runtime = base or RagRuntimeConfig.from_env()
    updates: dict[str, Any] = {
        "trace_enabled": True,
        "top_k": config.top_k,
        "retrieval_strategy": config.retrieval_strategy,
        "chunk_strategy": config.chunk_strategy,
        "chat_model": config.model,
        "temperature": config.temperature,
        "max_chunks": config.max_chunks,
        "max_context_length": config.max_context_length,
        "expand_parent_context": config.expand_parent_context,
        "max_tokens": config.max_tokens,
        "reranker": "dashscope" if config.rerank else "passthrough",
    }
    if config.collection_name:
        updates["qdrant_collection"] = config.collection_name
    return runtime.model_copy(update=updates)


async def run_experiment(
    dataset: ExperimentDataset,
    config: ExperimentConfig,
    *,
    repo_root: Path,
    out_dir: Path,
    force_reindex: bool = False,
    runner_factory: RunnerFactory | None = None,
    prepare: bool = True,
    runtime_base: RagRuntimeConfig | None = None,
) -> dict[str, Any]:
    """执行完整实验并写入 results JSON。"""
    runtime = experiment_to_runtime_config(config, base=runtime_base)
    prep_info: dict[str, Any] = {"status": "skipped", "reason": "prepare_disabled"}
    if prepare:
        prep_info = await prepare_index_if_needed(
            config,
            runtime,
            repo_root=repo_root,
            force_reindex=force_reindex,
        )

    factory = runner_factory or create_rag_runner
    runner = factory(runtime)

    case_rows: list[dict[str, Any]] = []
    judge: LLMJudge | None = None
    if llm_judge_enabled():
        router = getattr(runner, "model_router", None)
        alias = getattr(runner, "model_alias", runtime.model_alias)
        if router is not None:
            judge = LLMJudge(router, model_alias=alias)

    for case in dataset.cases:
        row = await _run_one_case(runner, case, config=config, judge=judge)
        case_rows.append(row)

    summary = {
        "experiment_id": config.experiment_id,
        "label": config.label(),
        "config": config.model_dump(mode="json"),
        "prepare": prep_info,
        "dataset_name": dataset.dataset_name,
        "case_count": len(case_rows),
        "aggregates": aggregate_metrics(case_rows),
        "cases": case_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"experiment_{config.experiment_id}.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary["result_path"] = str(out_path)
    return summary


async def run_experiment_with_mock_runner(
    dataset: ExperimentDataset,
    config: ExperimentConfig,
    *,
    out_dir: Path,
    run_fn: Callable[[str], Awaitable[tuple[str, TraceRecord]]],
) -> dict[str, Any]:
    """单测用：不依赖 Qdrant/LLM，仅走 metrics + 落盘。"""
    case_rows: list[dict[str, Any]] = []
    for case in dataset.cases:
        answer, trace = await run_fn(case.question)
        metrics = compute_case_metrics(trace, case, k=config.top_k)
        if not metrics.get("answer"):
            metrics["answer"] = answer
        case_rows.append(
            {
                "id": case.id,
                "question": case.question,
                "category": case.category,
                "difficulty": case.difficulty,
                "metrics": metrics,
            }
        )
    summary = {
        "experiment_id": config.experiment_id,
        "label": config.label(),
        "config": config.model_dump(mode="json"),
        "prepare": {"status": "skipped", "reason": "mock"},
        "dataset_name": dataset.dataset_name,
        "case_count": len(case_rows),
        "aggregates": aggregate_metrics(case_rows),
        "cases": case_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"experiment_{config.experiment_id}.json"
    out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary["result_path"] = str(out_path)
    return summary


async def _run_one_case(
    runner: RAGRunner,
    case: ExperimentCase,
    *,
    config: ExperimentConfig,
    judge: LLMJudge | None,
) -> dict[str, Any]:
    answer = await runner.run(case.question)
    trace = runner.last_trace
    if trace is None:
        raise RuntimeError("实验需要 TraceRecord；请确保 trace_enabled=True")
    metrics = compute_case_metrics(trace, case, k=config.top_k)
    if not metrics.get("answer"):
        metrics["answer"] = answer
    row: dict[str, Any] = {
        "id": case.id,
        "question": case.question,
        "category": case.category,
        "difficulty": case.difficulty,
        "metrics": metrics,
    }
    if judge is not None:
        try:
            row["judge"] = await judge.evaluate(
                case.question,
                str(metrics.get("answer") or ""),
                case.reference_answer,
            )
        except Exception as exc:  # noqa: BLE001 — 记录后继续
            row["judge_error"] = str(exc)
    return row


def load_dataset_and_config(
    dataset_path: Path | str,
    config_path: Path | str,
) -> tuple[ExperimentDataset, ExperimentConfig]:
    from langgraph_rag.experiments.config import load_experiment_config

    return load_experiment_dataset(dataset_path), load_experiment_config(config_path)
