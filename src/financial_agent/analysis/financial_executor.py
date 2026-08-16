"""基于 Evidence Ledger 执行确定性财务计算。"""

from __future__ import annotations

from uuid import uuid4

from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.analysis.facts import ensure_fact_table
from financial_agent.analysis.financial_extractor import (
    ExtractedMetric,
    build_peer_comparison_matrix,
    group_metrics_by_subject,
    series_by_metric,
)
from financial_agent.evidence.claim_factory import format_calculation_claim
from financial_agent.evidence.fact_table import FactTable
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    PeerComparisonMatrix,
    ResearchTask,
    TaskResult,
)
from financial_agent.executor.capabilities import (
    BANK_METRICS,
    DEFAULT_FINANCIAL_METRICS,
    normalize_metrics,
)


class FinancialExecutor:
    def __init__(
        self,
        tool_executor: ToolExecutor,
        *,
        allow_sample_fallback: bool = False,
        trace_collector: TraceCollector | None = None,
    ) -> None:
        self.tool_executor = tool_executor
        self.allow_sample_fallback = allow_sample_fallback
        self.trace = trace_collector

    async def _exec_tool(self, name: str, args: dict, ctx: RunContext):
        if self.trace is None:
            return await self.tool_executor.execute(name, args, ctx)
        with self.trace.span(
            f"tool:{name}", input={"tool": name, "args_keys": list(args)}
        ) as span:
            result = await self.tool_executor.execute(name, args, ctx)
            output = result.output if isinstance(result.output, dict) else {}
            span.output = {
                "success": result.success,
                "error": result.error,
                "calc_id": (output.get("calculation") or {}).get("id"),
            }
            return result

    @staticmethod
    def _metrics_from_facts(
        table: FactTable,
        *,
        default_ticker: str | None = None,
        default_company: str | None = None,
    ) -> list[ExtractedMetric]:
        """仅从 FactTable 构造计算输入；禁止读 Evidence.content。"""
        out: list[ExtractedMetric] = []
        default_norm = (
            str(default_ticker).zfill(6) if default_ticker else ""
        )
        for fact in table.list_facts():
            if fact.provenance == "calc_derived":
                continue
            raw = str(fact.ticker or "").strip()
            # 空/"000000" 视为缺失，回落到执行上下文 ticker
            if not raw or raw == "000000":
                ticker = default_norm
            else:
                ticker = raw.zfill(6) if raw.isdigit() else raw
            company = fact.company or default_company or ticker
            out.append(
                ExtractedMetric(
                    fact.metric,
                    fact.period or None,
                    float(fact.value),
                    fact.currency or "CNY",
                    fact.unit or "",
                    fact.source_evidence_id or "",
                    ticker,
                    company,
                )
            )
        return out

    @staticmethod
    def _series_for_subject(
        metrics: list[ExtractedMetric],
        *,
        ticker: str | None = None,
        company: str | None = None,
    ) -> dict[str, list[ExtractedMetric]]:
        return {
            metric: series_by_metric(
                metrics, metric, ticker=ticker, company=company
            )
            for metric in (
                "revenue",
                "net_profit",
                "gross_profit",
                "equity",
                "total_assets",
                "total_liabilities",
                "operating_cash_flow",
                "investing_cash_flow",
            )
        }

    async def _compute_for_subject(
        self,
        *,
        task: ResearchTask,
        ctx: RunContext,
        entity: str,
        ticker: str | None,
        requested: list[str],
        series: dict[str, list[ExtractedMetric]],
        warnings: list[str],
        extracted: list[ExtractedMetric] | None = None,
    ) -> tuple[list[CalculationResult], list[Claim], list[str]]:
        revenues = series["revenue"]
        profits = series["net_profit"]
        local_warnings = list(warnings)
        extracted = list(extracted or [])
        if len(revenues) < 2 and len(profits) >= 2:
            local_warnings.append("revenue_series_missing_use_net_profit")
            revenues = profits

        need_series = any(m in requested for m in ("revenue_growth", "cagr"))
        if len(revenues) < 2 and need_series:
            return [], [], local_warnings + ["extract_insufficient", "error_code:missing_fact"]

        specs: list[tuple[str, dict, str, list[str]]] = []

        def add_ratio(
            metric: str,
            numerators: list[ExtractedMetric],
            denominators: list[ExtractedMetric],
            *,
            all_periods: bool = True,
        ) -> None:
            if metric not in requested or not numerators or not denominators:
                return
            pairs: list[tuple[ExtractedMetric, ExtractedMetric]] = []
            if all_periods:
                den_by_period = {str(d.period): d for d in denominators if d.period}
                for numerator in numerators:
                    denominator = den_by_period.get(str(numerator.period))
                    if denominator is None:
                        continue
                    pairs.append((numerator, denominator))
            if not pairs:
                numerator = numerators[-1]
                denominator = next(
                    (
                        row
                        for row in reversed(denominators)
                        if row.period == numerator.period
                    ),
                    denominators[-1],
                )
                pairs = [(numerator, denominator)]
            for numerator, denominator in pairs:
                specs.append(
                    (
                        metric,
                        {
                            "numerator": numerator.value,
                            "denominator": denominator.value,
                        },
                        str(numerator.period),
                        [
                            numerator.source_evidence_id,
                            denominator.source_evidence_id,
                        ],
                    )
                )

        if len(revenues) >= 2:
            latest, previous, first = revenues[-1], revenues[-2], revenues[0]
            if "revenue_growth" in requested:
                specs.append(
                    (
                        "revenue_growth",
                        {"current": latest.value, "previous": previous.value},
                        f"{previous.period}-{latest.period}",
                        [latest.source_evidence_id, previous.source_evidence_id],
                    )
                )
            if "cagr" in requested:
                specs.append(
                    (
                        "cagr",
                        {
                            "start_value": first.value,
                            "end_value": latest.value,
                            "years": max(1.0, float(len(revenues) - 1)),
                        },
                        f"{first.period}-{latest.period}",
                        [first.source_evidence_id, latest.source_evidence_id],
                    )
                )
            if "margin" in requested and "net_margin" not in requested:
                add_ratio("margin", profits, revenues)
        if len(profits) >= 2 and "earnings_growth" in requested:
            latest_p, previous_p = profits[-1], profits[-2]
            specs.append(
                (
                    "earnings_growth",
                    {"current": latest_p.value, "previous": previous_p.value},
                    f"{previous_p.period}-{latest_p.period}",
                    [latest_p.source_evidence_id, previous_p.source_evidence_id],
                )
            )
        add_ratio("net_margin", profits, revenues)
        add_ratio("gross_margin", series["gross_profit"], revenues)
        add_ratio("roe", profits, series["equity"])
        add_ratio("roa", profits, series["total_assets"])
        add_ratio("debt_ratio", series["total_liabilities"], series["total_assets"])

        if "ocf" in requested and series["operating_cash_flow"]:
            row = series["operating_cash_flow"][-1]
            specs.append(
                ("ocf", {"value": row.value}, str(row.period), [row.source_evidence_id])
            )
        if (
            "fcf" in requested
            and series["operating_cash_flow"]
            and series["investing_cash_flow"]
        ):
            ocf = series["operating_cash_flow"][-1]
            icf = next(
                (
                    row
                    for row in reversed(series["investing_cash_flow"])
                    if row.period == ocf.period
                ),
                series["investing_cash_flow"][-1],
            )
            specs.append(
                (
                    "fcf",
                    {
                        "operating_cash_flow": ocf.value,
                        "investing_cash_flow": icf.value,
                    },
                    str(ocf.period),
                    [ocf.source_evidence_id, icf.source_evidence_id],
                )
            )

        calculations: list[CalculationResult] = []
        claims: list[Claim] = []
        label = entity
        # THS 已给毛利率/ROE 等：无 raw 分子时透传为 calculation
        tick = str(ticker or "").zfill(6) if ticker else ""
        for metric in ("gross_margin", "net_margin", "roe"):
            if metric not in requested:
                continue
            if any(s[0] == metric for s in specs):
                continue
            for row in extracted:
                if row.metric != metric:
                    continue
                if tick and row.ticker and row.ticker != tick:
                    continue
                calculations.append(
                    CalculationResult(
                        id=f"calc_{uuid4().hex[:10]}",
                        metric=metric,
                        inputs={"value": float(row.value)},
                        formula="provider_ratio",
                        value=float(row.value),
                        unit="ratio",
                        period=str(row.period or ""),
                        currency="CNY",
                        source_evidence_ids=[row.source_evidence_id]
                        if row.source_evidence_id
                        else [],
                        metadata={"ticker": tick, "company": label},
                    )
                )

        if not specs and not calculations:
            return [], [], local_warnings + ["error_code:unsupported_metric"]

        for metric, inputs, calc_period, ids in specs:
            if metric == "ocf":
                calc = CalculationResult(
                    id=f"calc_{uuid4().hex[:10]}",
                    metric=metric,
                    inputs=inputs,
                    formula="operating_cash_flow",
                    value=float(inputs["value"]),
                    unit="亿元",
                    period=calc_period,
                    currency="CNY",
                    source_evidence_ids=sorted(set(ids)),
                    metadata={"ticker": ticker or "", "company": label},
                )
            elif metric == "fcf":
                calc = CalculationResult(
                    id=f"calc_{uuid4().hex[:10]}",
                    metric=metric,
                    inputs=inputs,
                    formula="operating_cash_flow + investing_cash_flow",
                    value=float(inputs["operating_cash_flow"])
                    + float(inputs["investing_cash_flow"]),
                    unit="亿元",
                    period=calc_period,
                    currency="CNY",
                    source_evidence_ids=sorted(set(ids)),
                    metadata={"ticker": ticker or "", "company": label},
                )
            else:
                tool_metric = (
                    "margin"
                    if metric
                    in {"net_margin", "gross_margin", "roe", "roa", "debt_ratio"}
                    else "revenue_growth"
                    if metric == "earnings_growth"
                    else metric
                )
                result = await self._exec_tool(
                    "financial_calculator",
                    {
                        "metric": tool_metric,
                        "inputs": inputs,
                        "period": calc_period,
                        "unit": "ratio",
                        "currency": "CNY",
                        "source_evidence_ids": sorted(set(ids)),
                    },
                    ctx,
                )
                if not result.success:
                    local_warnings.append(
                        f"calculation_failed:{label}:{metric}:{result.error}"
                    )
                    continue
                calc = CalculationResult.model_validate(
                    (result.output or {})["calculation"]
                )
                updates = {
                    "metadata": {
                        **dict(calc.metadata or {}),
                        "ticker": ticker or "",
                        "company": label,
                    }
                }
                if calc.metric != metric:
                    updates["metric"] = metric
                calc = calc.model_copy(update=updates)
            calculations.append(calc)
            claims.append(format_calculation_claim(calc, entity=label))
        return calculations, claims, local_warnings

    @staticmethod
    def _attach_calc_lineage(
        matrix: PeerComparisonMatrix | None,
        calculations: list[CalculationResult],
    ) -> PeerComparisonMatrix | None:
        if matrix is None:
            return None
        calc_ids = [c.id for c in calculations]
        rows = []
        for row in matrix.rows:
            matched = [
                c.id
                for c in calculations
                if c.metric == row.metric
                and str((c.metadata or {}).get("ticker") or "") == row.ticker
            ]
            rows.append(
                row.model_copy(
                    update={"calculation_ids": matched or list(row.calculation_ids)}
                )
            )
        return matrix.model_copy(
            update={
                "rows": rows,
                "calculation_ids": sorted(set(calc_ids)),
                "metadata": {
                    **dict(matrix.metadata or {}),
                    "lineage_kind": "evidence_calculation_ids",
                },
            }
        )

    async def execute(
        self,
        task: ResearchTask,
        *,
        ctx: RunContext,
        entity: str,
        ticker: str | None = None,
        evidence_ids: list[str] | None = None,
        evidence: list[Evidence] | None = None,
    ) -> TaskResult:
        ledger = list(evidence or [])
        requested, unsupported = normalize_metrics(
            task.metrics,
            task_type=task.type,
            fallback=DEFAULT_FINANCIAL_METRICS,
        )
        warnings: list[str] = []
        if unsupported:
            warnings.extend(
                [
                    f"unsupported_metric:{','.join(unsupported)};fallback:{','.join(requested)}",
                    "error_code:unsupported_metric",
                ]
            )

        bank_requested = [metric for metric in requested if metric in BANK_METRICS]
        requested = [metric for metric in requested if metric not in BANK_METRICS]
        gap_claims: list[Claim] = []
        if bank_requested:
            labels = {
                "npl_ratio": "不良贷款率",
                "capital_adequacy": "资本充足率",
                "nim": "净息差",
                "provision_coverage": "拨备覆盖率",
            }
            names = "、".join(labels.get(metric, metric) for metric in bank_requested)
            gap_claims.append(
                Claim(
                    id=f"claim_{uuid4().hex[:10]}",
                    text=f"{entity}：当前数据源未提供银行监管指标（{names}）的可审计结构化事实。",
                    evidence_ids=list(evidence_ids or [])[:3],
                    calculation_ids=[],
                    confidence=0.35,
                    claim_type="text",
                )
            )
            warnings.extend(["bank_metrics_unavailable", "error_code:missing_fact"])
            if not requested:
                return TaskResult(
                    task_id=task.id,
                    success=True,
                    claims=gap_claims,
                    warnings=warnings + ["partial_bank_metrics_gap"],
                )

        # Fact 主路径：Evidence → FactTable → 计算输入（不读 content）
        fact_table = ensure_fact_table(ledger)
        extracted = self._metrics_from_facts(
            fact_table,
            default_ticker=str(ticker).zfill(6) if ticker else None,
            default_company=entity,
        )
        grouped = group_metrics_by_subject(extracted)
        # 过滤空主体；若主 ticker 指定且仅一条主体路径，也允许无 ticker 的旧数据
        subjects = [(t, c) for (t, c), rows in grouped.items() if rows]
        if ticker:
            ticker_norm = str(ticker).zfill(6)
            matched = [(t, c) for t, c in subjects if t == ticker_norm]
            # 多主体时保留全部，避免 peer 被主 ticker 过滤掉
            if len(subjects) <= 1 and matched:
                subjects = matched
            elif not subjects:
                subjects = [(ticker_norm, entity)]

        if not subjects:
            subjects = [(str(ticker or "").zfill(6) if ticker else "", entity)]

        # 样本 fallback：仅在单主体且序列不足时触发
        primary_ticker = str(ticker or subjects[0][0] or "").zfill(6) if (
            ticker or subjects[0][0]
        ) else None
        primary_series = self._series_for_subject(
            extracted, ticker=primary_ticker, company=None
        )
        need_series = any(m in requested for m in ("revenue_growth", "cagr"))
        if (
            len(subjects) <= 1
            and len(primary_series["revenue"]) < 2
            and need_series
            and self.allow_sample_fallback
        ):
            data_result = await self._exec_tool(
                "financial_data", {"company": entity, "ticker": ticker}, ctx
            )
            if not data_result.success:
                return TaskResult(
                    task_id=task.id,
                    success=False,
                    error=data_result.error,
                    warnings=warnings + ["error_code:provider_failed"],
                )
            warnings.append("used_tool_financial_fallback")
            ledger = [
                Evidence(
                    id=f"ev_fin_{uuid4().hex[:8]}",
                    source="tool_financial_fallback",
                    document=f"{entity}{row.get('period')}年度财务摘要",
                    period=str(row.get("period")),
                    content=(
                        f"{row.get('period')}年营业总收入{row.get('revenue')}亿元，"
                        f"净利润{row.get('net_profit')}亿元"
                    ),
                    metadata={
                        "company": entity,
                        "ticker": str(ticker or "").zfill(6) if ticker else "",
                        "subject_ticker": str(ticker or "").zfill(6) if ticker else "",
                        "subject_company": entity,
                        **{
                            key: row.get(key)
                            for key in (
                                "revenue",
                                "net_profit",
                                "eps",
                                "book_value_per_share",
                                "equity",
                                "total_assets",
                                "total_liabilities",
                                "operating_cash_flow",
                                "investing_cash_flow",
                                "gross_profit",
                            )
                        },
                    },
                )
                for row in list((data_result.output or {}).get("annuals") or [])
            ]
            fact_table = ensure_fact_table(ledger)
            extracted = self._metrics_from_facts(
                fact_table,
                default_ticker=str(ticker).zfill(6) if ticker else None,
                default_company=entity,
            )
            grouped = group_metrics_by_subject(extracted)
            subjects = [(t, c) for (t, c), rows in grouped.items() if rows] or [
                (str(ticker or "").zfill(6) if ticker else "", entity)
            ]

        if (
            len(subjects) <= 1
            and len(self._series_for_subject(extracted, ticker=primary_ticker)["revenue"])
            < 2
            and need_series
            and not self.allow_sample_fallback
        ):
            return TaskResult(
                task_id=task.id,
                success=False,
                error="财务年度数据不足",
                warnings=warnings + ["extract_insufficient", "error_code:missing_fact"],
            )

        calculations: list[CalculationResult] = []
        claims: list[Claim] = []
        for subject_ticker, subject_company in subjects:
            label = subject_company or subject_ticker or entity
            series = self._series_for_subject(
                extracted,
                ticker=subject_ticker or None,
                company=subject_company or None,
            )
            # 若按 company 过严导致空序列，回退仅按 ticker
            if not series["revenue"] and not series["net_profit"] and subject_ticker:
                series = self._series_for_subject(extracted, ticker=subject_ticker)
            calcs, sub_claims, sub_warnings = await self._compute_for_subject(
                task=task,
                ctx=ctx,
                entity=label,
                ticker=subject_ticker or None,
                requested=requested,
                series=series,
                warnings=[],
                extracted=extracted,
            )
            calculations.extend(calcs)
            claims.extend(sub_claims)
            for w in sub_warnings:
                if w not in warnings:
                    warnings.append(w)

        if not calculations and not gap_claims:
            # 兼容旧行为：无 specs 时尝试默认指标重跑一次（单主体）
            if len(subjects) <= 1 and any(
                series_by_metric(extracted, "revenue", ticker=primary_ticker)
            ):
                return await self.execute(
                    task.model_copy(update={"metrics": list(DEFAULT_FINANCIAL_METRICS)}),
                    ctx=ctx,
                    entity=entity,
                    ticker=ticker,
                    evidence_ids=evidence_ids,
                    evidence=ledger,
                )
            return TaskResult(
                task_id=task.id,
                success=False,
                error="无可用计算规格：指标不受支持或事实不足",
                warnings=warnings + ["error_code:unsupported_metric"],
            )

        matrix = self._attach_calc_lineage(
            build_peer_comparison_matrix(
                extracted,
                topic=(
                    "competition"
                    if (task.retrieval_filters or {}).get("topic") == "competition"
                    else "peer_comparison"
                ),
            ),
            calculations,
        )
        peer_matrices = [matrix] if matrix is not None else []
        all_claims = gap_claims + claims
        return TaskResult(
            task_id=task.id,
            success=bool(calculations or gap_claims),
            evidence=[],
            calculations=calculations,
            claims=all_claims,
            peer_matrices=peer_matrices,
            error=None if calculations or gap_claims else "未生成计算结果",
            warnings=warnings,
            metadata={
                "subject_count": len(subjects),
                "subjects": [
                    {"ticker": t, "company": c} for t, c in subjects
                ],
                "peer_matrix_ids": [m.id for m in peer_matrices],
            },
        )
