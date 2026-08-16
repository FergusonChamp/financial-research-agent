"""Offline RAG Benchmark：Stage A/B/C 分阶段实跑。

用法:
  python scripts/run_rag_benchmark.py --stage all --clean-results
  python scripts/run_rag_benchmark.py --stage A --limit 2
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.experiments.config import (  # noqa: E402
    ExperimentConfig,
    generate_stage_a_configs,
    generate_stage_b_configs,
    generate_stage_c_configs,
    load_experiment_config,
    write_benchmark_config_files,
    write_stage_a_configs,
    write_stage_configs,
)
from langgraph_rag.experiments.dataset_builder import load_experiment_dataset  # noqa: E402
from langgraph_rag.experiments.ranking import pick_winner  # noqa: E402
from langgraph_rag.experiments.report import (  # noqa: E402
    write_latest_summary,
    write_report,
)
from langgraph_rag.experiments.runner import run_experiment  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "rag_benchmark_questions.json"
DEFAULT_OUT = ROOT / "experiments" / "results"
DEFAULT_CONFIGS = ROOT / "experiments" / "configs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAG optimization benchmark")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS)
    p.add_argument("--write-configs", action="store_true", help="写 Stage A + legacy benchmark")
    p.add_argument("--force-reindex", action="store_true")
    p.add_argument("--no-prepare", action="store_true")
    p.add_argument("--clean-results", action="store_true", help="清除旧 experiment_*.json")
    p.add_argument("--limit", type=int, default=None, help="每配置仅跑前 N 题（冒烟）")
    p.add_argument(
        "--stage",
        choices=("A", "B", "C", "all", "legacy"),
        default="all",
        help="A=chunk trio; B=top_k; C=context; all=顺序跑; legacy=旧 benchmark_*.json",
    )
    p.add_argument(
        "--winner-config",
        type=Path,
        default=None,
        help="Stage B/C 使用的 winner config（默认从 Stage A 结果选）",
    )
    p.add_argument("--config", type=Path, default=None, help="只跑单个 config JSON")
    return p.parse_args(argv)


def _clean_results(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("experiment_*.json"):
        path.unlink(missing_ok=True)
    for name in ("latest.json", "report.md", "ranking.md"):
        p = out_dir / name
        if p.is_file():
            p.unlink()


async def _run_configs(
    dataset,
    configs: list[ExperimentConfig],
    *,
    out_dir: Path,
    force_reindex: bool,
    prepare: bool,
) -> list[dict]:
    summaries: list[dict] = []
    for config in configs:
        print(f"==> {config.experiment_id}: {config.label()}")
        result = await run_experiment(
            dataset,
            config,
            repo_root=ROOT,
            out_dir=out_dir,
            force_reindex=force_reindex,
            prepare=prepare and not config.skip_prepare,
        )
        summaries.append(result)
        agg = result.get("aggregates") or {}
        print(
            f"    recall={agg.get('recall', 0):.3f} "
            f"mrr={agg.get('mrr', 0):.3f} "
            f"keyword={agg.get('keyword', 0):.3f} "
            f"latency={agg.get('latency', 0):.0f}ms"
        )
    return summaries


def _winner_to_config(winner_row: dict) -> ExperimentConfig:
    raw = winner_row.get("config") or {}
    return ExperimentConfig.model_validate(raw)


async def amain(args: argparse.Namespace) -> int:
    if args.write_configs:
        a_paths = write_stage_a_configs(args.configs_dir)
        b_paths = write_benchmark_config_files(args.configs_dir)
        print(f"wrote Stage A ({len(a_paths)}) + legacy ({len(b_paths)}) configs")

    if args.clean_results:
        _clean_results(args.out_dir)
        print(f"cleaned {args.out_dir}")

    if not args.dataset.is_file():
        print(f"ERROR: dataset missing: {args.dataset}", file=sys.stderr)
        return 1

    dataset = load_experiment_dataset(args.dataset)
    if args.limit is not None:
        dataset = dataset.model_copy(update={"cases": dataset.cases[: args.limit]})

    prepare = not args.no_prepare
    all_summaries: list[dict] = []

    if args.config is not None:
        cfg = load_experiment_config(args.config)
        all_summaries = await _run_configs(
            dataset,
            [cfg],
            out_dir=args.out_dir,
            force_reindex=args.force_reindex,
            prepare=prepare,
        )
    elif args.stage == "legacy":
        paths = sorted(args.configs_dir.glob("benchmark_*.json"))
        if not paths:
            paths = write_benchmark_config_files(args.configs_dir)
        configs = [load_experiment_config(p) for p in paths]
        all_summaries = await _run_configs(
            dataset,
            configs,
            out_dir=args.out_dir,
            force_reindex=args.force_reindex,
            prepare=prepare,
        )
    else:
        # Stage A
        if args.stage in {"A", "all"}:
            write_stage_a_configs(args.configs_dir)
            stage_a = generate_stage_a_configs()
            print("--- Stage A: Chunk Strategy ---")
            a_results = await _run_configs(
                dataset,
                stage_a,
                out_dir=args.out_dir,
                force_reindex=args.force_reindex,
                prepare=prepare,
            )
            all_summaries.extend(a_results)

        winner: ExperimentConfig | None = None
        if args.winner_config is not None:
            winner = load_experiment_config(args.winner_config)
        elif args.stage in {"B", "C", "all"}:
            # 从已有 Stage A 结果或本轮结果选 winner
            pool = [
                r
                for r in all_summaries
                if str(r.get("experiment_id", "")).startswith("stage_a_")
            ]
            if not pool:
                # 尝试从磁盘加载
                from langgraph_rag.experiments.report import load_experiment_results

                pool = [
                    r
                    for r in load_experiment_results(args.out_dir)
                    if str(r.get("experiment_id", "")).startswith("stage_a_")
                ]
            picked = pick_winner(pool) if pool else None
            if picked is None:
                print("ERROR: 无法确定 Stage A winner", file=sys.stderr)
                return 1
            winner = _winner_to_config(picked)
            print(f"Stage A winner: {winner.experiment_id} / {winner.label()}")

        if args.stage in {"B", "all"} and winner is not None:
            print("--- Stage B: top_k sweep ---")
            stage_b = generate_stage_b_configs(winner)
            write_stage_configs(stage_b, args.configs_dir)
            b_results = await _run_configs(
                dataset,
                stage_b,
                out_dir=args.out_dir,
                force_reindex=args.force_reindex,
                prepare=prepare,
            )
            all_summaries.extend(b_results)

        if args.stage in {"C", "all"} and winner is not None:
            print("--- Stage C: context / expand ---")
            stage_c = generate_stage_c_configs(winner)
            write_stage_configs(stage_c, args.configs_dir)
            c_results = await _run_configs(
                dataset,
                stage_c,
                out_dir=args.out_dir,
                force_reindex=args.force_reindex,
                prepare=prepare,
            )
            all_summaries.extend(c_results)

    # 汇总：磁盘上全部 experiment_*.json（避免只含本轮）
    from langgraph_rag.experiments.report import load_experiment_results

    disk_results = load_experiment_results(args.out_dir)
    use_results = disk_results or all_summaries
    write_latest_summary(use_results, args.out_dir)
    report = write_report(args.out_dir)
    print(f"latest: {args.out_dir / 'latest.json'}")
    print(f"report: {report}")
    print(f"ranking: {args.out_dir / 'ranking.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(amain(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
