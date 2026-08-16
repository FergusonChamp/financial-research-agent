"""只读实验/benchmark 结果，供 Evaluation 页展示。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
EVAL_RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
MATRIX_HINT = (
    "Matrix results missing. Run: "
    "python scripts/compare_rag_matrix.py --limit 3 --no-prepare"
)


def _load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _row_from_experiment(item: dict[str, Any]) -> dict[str, Any]:
    cfg = item.get("config") or {}
    metrics = item.get("metrics") or item.get("aggregates") or {}
    return {
        "experiment_id": item.get("experiment_id") or cfg.get("experiment_id"),
        "label": item.get("label")
        or cfg.get("chunk_strategy")
        or item.get("experiment_id"),
        "chunk_strategy": cfg.get("chunk_strategy"),
        "retrieval_strategy": cfg.get("retrieval_strategy"),
        "top_k": cfg.get("top_k"),
        "recall": metrics.get("recall", metrics.get("recall_at_k")),
        "mrr": metrics.get("mrr"),
        "precision": metrics.get("precision", metrics.get("precision_at_k")),
        "latency_ms": metrics.get("latency", metrics.get("latency_ms")),
        "citation_accuracy": metrics.get("citation_accuracy"),
        "rerank": cfg.get("rerank"),
        "score": metrics.get("score"),
    }


def _looks_like_matrix(payload: dict[str, Any], rows: list[dict[str, Any]]) -> bool:
    """Matrix：显式 kind，或覆盖多种 retrieval / rerank。"""
    kind = str(payload.get("kind") or payload.get("result_type") or "").lower()
    if kind in {"matrix", "rag_matrix"}:
        return True
    retrievals = {
        str(r.get("retrieval_strategy") or "")
        for r in rows
        if r.get("retrieval_strategy")
    }
    reranks = {r.get("rerank") for r in rows}
    return len(retrievals) >= 2 or (True in reranks and False in reranks)


def _extract_experiment_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_list = payload.get("experiments")
    if not isinstance(raw_list, list) or not raw_list:
        return []
    rows: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        if "aggregates" in item and "config" in item:
            rows.append(_row_from_experiment(item))
        elif "aggregates" in item:
            rows.append(
                _row_from_experiment(
                    {
                        "experiment_id": item.get("experiment_id"),
                        "label": item.get("label"),
                        "config": item.get("config") or {},
                        "aggregates": item.get("aggregates"),
                    }
                )
            )
        else:
            rows.append(_row_from_experiment(item))
    return rows


def load_evaluation_summary(
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """优先展示 matrix；缺失时给出明确 hint，不把 stage dense-only 伪装成矩阵。"""
    root = results_dir or RESULTS_DIR
    matrix_path = EVAL_RESULTS_DIR / "rag_matrix_latest.json"
    matrix_payload = _load_json(matrix_path)
    matrix_rows: list[dict[str, Any]] = []
    if isinstance(matrix_payload, dict):
        matrix_rows = _extract_experiment_rows(matrix_payload)

    if matrix_rows and _looks_like_matrix(matrix_payload or {}, matrix_rows):
        ranking_preview = None
        ranking_path = root / "ranking.md"
        if ranking_path.is_file():
            try:
                ranking_preview = "\n".join(
                    ranking_path.read_text(encoding="utf-8").splitlines()[:40]
                )
            except OSError:
                ranking_preview = None
        return {
            "available": True,
            "kind": "matrix",
            "result_type": "matrix",
            "source_path": str(matrix_path),
            "dataset": (matrix_payload or {}).get("dataset"),
            "generated_at": (matrix_payload or {}).get("generated_at"),
            "experiments": matrix_rows,
            "ranking_preview": ranking_preview,
            "hint": None,
        }

    # Stage / 其他 experiments：仅作为 secondary，并标明非 matrix
    stage_rows: list[dict[str, Any]] = []
    source_path: str | None = None
    dataset = None
    generated_at = None
    for candidate in (root / "latest.json",):
        latest = _load_json(candidate)
        if not isinstance(latest, dict):
            continue
        rows = _extract_experiment_rows(latest)
        if not rows:
            continue
        # 跳过被误放到 evaluation/results/latest.json 且无 experiments 的 legacy 文件
        if _looks_like_matrix(latest, rows):
            # 非标准路径的 matrix 摘要
            return {
                "available": True,
                "kind": "matrix",
                "result_type": "matrix",
                "source_path": str(candidate),
                "dataset": latest.get("dataset"),
                "generated_at": latest.get("generated_at"),
                "experiments": rows,
                "ranking_preview": None,
                "hint": None,
            }
        stage_rows = rows
        source_path = str(candidate)
        dataset = latest.get("dataset")
        generated_at = latest.get("generated_at") or latest.get("created_at")
        break

    if not stage_rows:
        for path in sorted(root.glob("experiment_stage_*.json")):
            data = _load_json(path)
            if isinstance(data, dict):
                stage_rows.append(_row_from_experiment(data))
                source_path = str(path)

    ranking_preview: str | None = None
    ranking_path = root / "ranking.md"
    if ranking_path.is_file():
        try:
            text = ranking_path.read_text(encoding="utf-8")
            ranking_preview = "\n".join(text.splitlines()[:40])
        except OSError:
            ranking_preview = None

    if stage_rows:
        return {
            "available": True,
            "kind": "stage",
            "result_type": "stage",
            "source_path": source_path,
            "dataset": dataset,
            "generated_at": generated_at,
            "experiments": stage_rows,
            "ranking_preview": ranking_preview,
            "hint": (
                f"{MATRIX_HINT} "
                "(当前展示的是 Stage A/B/C dense 结果，不是 chunk×retrieval×rerank 矩阵。)"
            ),
        }

    return {
        "available": False,
        "kind": "none",
        "result_type": "none",
        "source_path": None,
        "dataset": None,
        "generated_at": None,
        "experiments": [],
        "ranking_preview": ranking_preview,
        "hint": MATRIX_HINT,
    }
