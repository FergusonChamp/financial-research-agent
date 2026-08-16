"""实验配置：参数空间、baseline 与 benchmark curated 网格。"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


def derive_collection_name(
    chunk_strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    *,
    semantic_threshold: float | None = None,
    parent_size: int | None = None,
    child_size: int | None = None,
) -> str:
    """命名 Qdrant collection，保证不同切块参数隔离。"""
    safe = chunk_strategy.strip().lower().replace("-", "_")
    if safe == "semantic" and semantic_threshold is not None:
        thr = str(semantic_threshold).replace(".", "p")
        return f"rag_exp_{safe}_t{thr}_lim{chunk_size}"
    if safe == "parent_child" and parent_size is not None and child_size is not None:
        return f"rag_exp_{safe}_p{parent_size}_c{child_size}"
    return f"rag_exp_{safe}_s{chunk_size}_o{chunk_overlap}"


class ExperimentConfig(BaseModel):
    """单次 RAG 实验 / Benchmark 参数。"""

    experiment_id: str = "exp"
    chunk_strategy: str = "recursive"
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    semantic_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    parent_size: int = Field(default=2000, gt=0)
    child_size: int = Field(default=500, gt=0)
    child_overlap: int = Field(default=50, ge=0)
    expand_parent_context: bool = False
    retrieval_strategy: str = "dense"
    top_k: int = Field(default=5, gt=0)
    max_context_length: int = Field(default=4000, gt=0)
    max_chunks: int | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    model: str = "deepseek-v4-pro"
    rerank: bool = False
    collection_name: str | None = None
    skip_prepare: bool = False
    processed_docs_dir: str = "data/processed_documents"

    @model_validator(mode="after")
    def _fill_collection(self) -> ExperimentConfig:
        if not self.collection_name:
            object.__setattr__(
                self,
                "collection_name",
                derive_collection_name(
                    self.chunk_strategy,
                    self.chunk_size,
                    self.chunk_overlap,
                    semantic_threshold=self.semantic_threshold,
                    parent_size=self.parent_size,
                    child_size=self.child_size,
                ),
            )
        return self

    def label(self) -> str:
        """短标签，用于对比表。"""
        strat = self.chunk_strategy
        if strat == "parent_child":
            return f"parent_child p{self.parent_size}/c{self.child_size} k{self.top_k}"
        if strat == "semantic":
            return f"semantic t{self.semantic_threshold} k{self.top_k}"
        return f"{strat} s{self.chunk_size}/o{self.chunk_overlap} k{self.top_k}"

    def to_chunker_kwargs(self) -> dict:
        """映射到 ChunkerConfig 字段。"""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "semantic_threshold": self.semantic_threshold,
            "chunk_size_limit": self.chunk_size,
            "parent_size": self.parent_size,
            "child_size": self.child_size,
            "child_overlap": self.child_overlap,
        }


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(data)


def save_experiment_config(config: ExperimentConfig, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def generate_baseline_configs() -> list[ExperimentConfig]:
    """兼容 Phase 18：one-factor 网格（含 fixed/markdown）。"""
    base = dict(
        chunk_strategy="recursive",
        chunk_size=800,
        chunk_overlap=100,
        retrieval_strategy="dense",
        top_k=5,
        max_context_length=4000,
        temperature=0.2,
        model="deepseek-v4-pro",
        rerank=False,
    )
    configs: list[ExperimentConfig] = []
    seen: set[str] = set()

    def add(**overrides: object) -> None:
        payload = {**base, **overrides}
        cfg = ExperimentConfig.model_validate(payload)
        key = (
            f"{cfg.collection_name}|{cfg.retrieval_strategy}|{cfg.top_k}|"
            f"{cfg.max_context_length}|{cfg.temperature}"
        )
        if key in seen:
            return
        seen.add(key)
        configs.append(cfg)

    for strat in ("recursive", "fixed", "markdown"):
        add(experiment_id=f"baseline_chunk_{strat}", chunk_strategy=strat)
    for strat in ("dense", "metadata"):
        add(experiment_id=f"baseline_retrieval_{strat}", retrieval_strategy=strat)
    for k in (3, 5, 8, 10):
        add(experiment_id=f"baseline_topk_{k}", top_k=k)
    for size in (500, 800, 1200):
        add(experiment_id=f"baseline_size_{size}", chunk_size=size)
    for ov in (50, 100, 200):
        add(experiment_id=f"baseline_overlap_{ov}", chunk_overlap=ov)

    return [
        cfg.model_copy(update={"experiment_id": f"baseline_{i:03d}"})
        for i, cfg in enumerate(configs, start=1)
    ]


def generate_benchmark_configs() -> list[ExperimentConfig]:
    """Phase 19 curated 网格：策略三选一 + top_k / context / temperature。"""
    configs: list[ExperimentConfig] = []

    # Strategy trio @ k=5
    configs.append(
        ExperimentConfig(
            experiment_id="recursive_top5",
            chunk_strategy="recursive",
            chunk_size=800,
            chunk_overlap=100,
            top_k=5,
        )
    )
    configs.append(
        ExperimentConfig(
            experiment_id="semantic_top5",
            chunk_strategy="semantic",
            chunk_size=800,
            semantic_threshold=0.8,
            top_k=5,
        )
    )
    configs.append(
        ExperimentConfig(
            experiment_id="parent_child_top5",
            chunk_strategy="parent_child",
            parent_size=2000,
            child_size=500,
            child_overlap=50,
            expand_parent_context=True,
            top_k=5,
        )
    )

    # top_k sweep on recursive
    for k in (3, 5, 8, 10):
        if k == 5:
            continue  # already have recursive_top5
        configs.append(
            ExperimentConfig(
                experiment_id=f"recursive_topk_{k}",
                chunk_strategy="recursive",
                chunk_size=800,
                chunk_overlap=100,
                top_k=k,
            )
        )

    # max_context_length sweep
    for length in (2000, 4000, 8000):
        if length == 4000:
            continue
        configs.append(
            ExperimentConfig(
                experiment_id=f"recursive_ctx_{length}",
                chunk_strategy="recursive",
                chunk_size=800,
                chunk_overlap=100,
                top_k=5,
                max_context_length=length,
            )
        )

    # temperature sweep
    for temp in (0.0, 0.2, 0.5):
        if temp == 0.2:
            continue
        configs.append(
            ExperimentConfig(
                experiment_id=f"recursive_temp_{str(temp).replace('.', 'p')}",
                chunk_strategy="recursive",
                chunk_size=800,
                chunk_overlap=100,
                top_k=5,
                temperature=temp,
            )
        )

    # semantic threshold variants
    for thr in (0.75, 0.85):
        configs.append(
            ExperimentConfig(
                experiment_id=f"semantic_t{str(thr).replace('.', 'p')}",
                chunk_strategy="semantic",
                chunk_size=800,
                semantic_threshold=thr,
                top_k=5,
            )
        )

    return configs


def write_baseline_config_files(out_dir: Path | str) -> list[Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for cfg in generate_baseline_configs():
        path = root / f"{cfg.experiment_id}.json"
        save_experiment_config(cfg, path)
        paths.append(path)
    return paths


def write_benchmark_config_files(out_dir: Path | str) -> list[Path]:
    """写入 experiments/configs/benchmark_*.json。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for cfg in generate_benchmark_configs():
        path = root / f"benchmark_{cfg.experiment_id}.json"
        save_experiment_config(cfg, path)
        paths.append(path)
    return paths


def generate_matrix_configs() -> list[ExperimentConfig]:
    """chunk × retrieval × rerank 组合网格（评测）。"""
    combos: list[tuple[str, str, bool]] = [
        ("recursive", "dense", False),
        ("recursive", "hybrid", False),
        ("semantic", "dense", False),
        ("semantic", "hybrid", True),
        ("parent_child", "dense", False),
        ("parent_child", "hyde", False),
        ("parent_child", "hybrid", True),
    ]
    out: list[ExperimentConfig] = []
    for chunk, retrieval, rerank in combos:
        eid = f"matrix_{chunk}_{retrieval}_{'rr' if rerank else 'nor'}".replace(
            "-", "_"
        )
        kwargs: dict = dict(
            experiment_id=eid,
            chunk_strategy=chunk,
            retrieval_strategy=retrieval,
            top_k=5,
            max_context_length=4000,
            temperature=0.0,
            model="deepseek-v4-pro",
            rerank=rerank,
            chunk_size=800,
            chunk_overlap=100,
        )
        if chunk == "semantic":
            kwargs["semantic_threshold"] = 0.8
        if chunk == "parent_child":
            kwargs.update(
                parent_size=2000,
                child_size=500,
                child_overlap=50,
                expand_parent_context=True,
            )
        out.append(ExperimentConfig(**kwargs))
    return out


def generate_stage_a_configs() -> list[ExperimentConfig]:
    """Stage A：chunk strategy 对比（temp=0, k=5）。"""
    common = dict(
        chunk_size=800,
        chunk_overlap=100,
        retrieval_strategy="dense",
        top_k=5,
        max_context_length=4000,
        temperature=0.0,
        model="deepseek-v4-pro",
        rerank=False,
    )
    return [
        ExperimentConfig(
            experiment_id="stage_a_recursive",
            chunk_strategy="recursive",
            **common,
        ),
        ExperimentConfig(
            experiment_id="stage_a_semantic",
            chunk_strategy="semantic",
            semantic_threshold=0.8,
            **common,
        ),
        ExperimentConfig(
            experiment_id="stage_a_parent_child",
            chunk_strategy="parent_child",
            parent_size=2000,
            child_size=500,
            child_overlap=50,
            expand_parent_context=True,
            **common,
        ),
    ]


def write_stage_a_configs(out_dir: Path | str) -> list[Path]:
    """写出 stage_a_*.json + chunk_strategy_baseline.json 汇总。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    configs = generate_stage_a_configs()
    paths: list[Path] = []
    for cfg in configs:
        path = root / f"{cfg.experiment_id}.json"
        save_experiment_config(cfg, path)
        paths.append(path)
    baseline = root / "chunk_strategy_baseline.json"
    baseline.write_text(
        json.dumps(
            {"stage": "A", "configs": [c.model_dump(mode="json") for c in configs]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    paths.append(baseline)
    return paths


def generate_stage_b_configs(winner: ExperimentConfig) -> list[ExperimentConfig]:
    """Stage B：在 Stage A winner 上扫 top_k。"""
    configs: list[ExperimentConfig] = []
    for k in (3, 5, 8, 10):
        base = winner.model_dump(mode="json")
        base["top_k"] = k
        base["temperature"] = 0.0
        base["experiment_id"] = f"stage_b_{winner.chunk_strategy}_k{k}"
        base["collection_name"] = None  # 重新派生
        configs.append(ExperimentConfig.model_validate(base))
    return configs


def generate_stage_c_configs(winner: ExperimentConfig) -> list[ExperimentConfig]:
    """Stage C：context 长度；parent_child 另测 expand true/false。"""
    configs: list[ExperimentConfig] = []
    for length in (2000, 4000, 8000):
        base = winner.model_dump(mode="json")
        base["max_context_length"] = length
        base["top_k"] = 5
        base["temperature"] = 0.0
        base["experiment_id"] = f"stage_c_{winner.chunk_strategy}_ctx{length}"
        base["collection_name"] = None
        configs.append(ExperimentConfig.model_validate(base))

    if winner.chunk_strategy.replace("-", "_") == "parent_child":
        for expand in (True, False):
            base = winner.model_dump(mode="json")
            base["expand_parent_context"] = expand
            base["max_context_length"] = 4000
            base["top_k"] = 5
            base["temperature"] = 0.0
            base["experiment_id"] = (
                f"stage_c_parent_child_expand_{'true' if expand else 'false'}"
            )
            base["collection_name"] = None
            configs.append(ExperimentConfig.model_validate(base))
    return configs


def write_stage_configs(
    configs: list[ExperimentConfig],
    out_dir: Path | str,
) -> list[Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for cfg in configs:
        path = root / f"{cfg.experiment_id}.json"
        save_experiment_config(cfg, path)
        paths.append(path)
    return paths
