"""估值执行器：基于 FactTable / Evidence 计算 PE、PB。"""

from __future__ import annotations

from uuid import uuid4

from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.analysis.facts import ensure_fact_table, fact_series
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    ResearchTask,
    TaskResult,
)


class ValuationExecutor:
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
            f"tool:{name}",
            input={"tool": name, "args_keys": list(args.keys())},
        ) as span:
            result = await self.tool_executor.execute(name, args, ctx)
            out = result.output if isinstance(result.output, dict) else {}
            span.output = {
                "success": result.success,
                "error": result.error,
                "calc_id": (out.get("calculation") or {}).get("id"),
            }
            return result

    @staticmethod
    def _latest_fact(
        table,
        metric: str,
        *,
        ticker: str | None,
    ) -> tuple[float | None, str | None, str | None]:
        rows = fact_series(table, metric=metric, ticker=ticker)
        if not rows:
            rows = fact_series(table, metric=metric, ticker=None)
        if not rows:
            return None, None, None
        period, value, evid = rows[-1]
        return float(value), str(period or ""), evid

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
        table = ensure_fact_table(ledger)
        tick = str(ticker).zfill(6) if ticker else None
        price, price_period, price_evid = self._latest_fact(table, "price", ticker=tick)
        eps, eps_period, eps_evid = self._latest_fact(table, "eps", ticker=tick)
        bps, _, bps_evid = self._latest_fact(
            table, "book_value_per_share", ticker=tick
        )
        peer_pe, _, peer_pe_evid = self._latest_fact(table, "peer_pe", ticker=tick)
        peer_pb, _, peer_pb_evid = self._latest_fact(table, "peer_pb", ticker=tick)
        # 若 provider 已写入 pe/pb，可直接透传
        pe_direct, pe_direct_period, pe_direct_evid = self._latest_fact(
            table, "pe", ticker=tick
        )
        pb_direct, pb_direct_period, pb_direct_evid = self._latest_fact(
            table, "pb", ticker=tick
        )

        warnings: list[str] = []
        from financial_agent.executor.capabilities import (
            DEFAULT_VALUATION_METRICS,
            normalize_metrics,
        )

        requested, unsupported = normalize_metrics(
            task.metrics,
            task_type=task.type,
            fallback=DEFAULT_VALUATION_METRICS,
        )
        if unsupported:
            warnings.append(
                f"unsupported_metric:{','.join(unsupported)};fallback:{','.join(requested)}"
            )

        if price is None and self.allow_sample_fallback:
            data_res = await self._exec_tool(
                "financial_data",
                {"company": entity, "ticker": ticker},
                ctx,
            )
            if data_res.success:
                warnings.append("used_tool_financial_fallback")
                market = dict((data_res.output or {}).get("market") or {})
                if market.get("price") is not None:
                    price = float(market["price"])
                    price_period = str(market.get("as_of_date") or "")
                if market.get("eps") is not None and eps is None:
                    eps = float(market["eps"])
                if market.get("book_value_per_share") is not None and bps is None:
                    bps = float(market["book_value_per_share"])
                for ev in (data_res.output or {}).get("evidence") or []:
                    try:
                        ledger.append(Evidence.model_validate(ev))
                    except Exception:  # noqa: BLE001
                        continue
                table = ensure_fact_table(ledger)

        calculations: list[CalculationResult] = []
        claims: list[Claim] = []
        metrics = requested or ["pe", "pb"]
        period = price_period or eps_period or pe_direct_period or ""

        if "pe" in metrics:
            if pe_direct is not None and (price is None or eps is None):
                calc = CalculationResult(
                    id=f"calc_{uuid4().hex[:10]}",
                    metric="pe",
                    inputs={"pe": pe_direct},
                    formula="provider_pe",
                    value=float(pe_direct),
                    unit="x",
                    period=pe_direct_period or period,
                    currency="CNY",
                    source_evidence_ids=sorted(
                        {*(evidence_ids or []), *( [pe_direct_evid] if pe_direct_evid else [])}
                    ),
                    metadata={"ticker": tick or "", "company": entity},
                )
                calculations.append(calc)
            elif price is not None and eps is not None and float(eps) != 0:
                source_ids = sorted(
                    {
                        *(evidence_ids or []),
                        *( [price_evid] if price_evid else []),
                        *( [eps_evid] if eps_evid else []),
                    }
                )
                pe_res = await self._exec_tool(
                    "financial_calculator",
                    {
                        "metric": "pe",
                        "inputs": {"price": price, "eps": eps},
                        "period": period,
                        "unit": "x",
                        "currency": "CNY",
                        "source_evidence_ids": source_ids,
                    },
                    ctx,
                )
                if pe_res.success:
                    pe = CalculationResult.model_validate(
                        (pe_res.output or {})["calculation"]
                    )
                    calculations.append(pe)
                    peer = peer_pe if peer_pe is not None else 0.0
                    if peer and pe.value > peer:
                        cmp_text = f"高于同业 PE {peer:.1f}x"
                    elif peer:
                        cmp_text = f"低于同业 PE {peer:.1f}x"
                    else:
                        cmp_text = "同业比较不可用"
                    claims.append(
                        Claim(
                            id=f"claim_{uuid4().hex[:10]}",
                            text=f"{entity} 当前 PE 为 {pe.value:.2f}x，{cmp_text}",
                            evidence_ids=source_ids
                            + ([peer_pe_evid] if peer_pe_evid else []),
                            calculation_ids=[pe.id],
                            confidence=0.85,
                            claim_type="numeric",
                        )
                    )
                else:
                    warnings.append(f"pe_calc_failed:{pe_res.error}")
            else:
                warnings.extend(
                    ["extract_insufficient_valuation", "error_code:missing_fact"]
                )

        if "pb" in metrics:
            if pb_direct is not None and (price is None or bps is None):
                calc = CalculationResult(
                    id=f"calc_{uuid4().hex[:10]}",
                    metric="pb",
                    inputs={"pb": pb_direct},
                    formula="provider_pb",
                    value=float(pb_direct),
                    unit="x",
                    period=pb_direct_period or period,
                    currency="CNY",
                    source_evidence_ids=sorted(
                        {
                            *(evidence_ids or []),
                            *( [pb_direct_evid] if pb_direct_evid else []),
                        }
                    ),
                    metadata={"ticker": tick or "", "company": entity},
                )
                calculations.append(calc)
            elif price is not None and bps is not None and float(bps) != 0:
                source_ids = sorted(
                    {
                        *(evidence_ids or []),
                        *( [price_evid] if price_evid else []),
                        *( [bps_evid] if bps_evid else []),
                    }
                )
                pb_res = await self._exec_tool(
                    "financial_calculator",
                    {
                        "metric": "pb",
                        "inputs": {
                            "price": price,
                            "book_value_per_share": bps,
                        },
                        "period": period,
                        "unit": "x",
                        "currency": "CNY",
                        "source_evidence_ids": source_ids,
                    },
                    ctx,
                )
                if pb_res.success:
                    pb = CalculationResult.model_validate(
                        (pb_res.output or {})["calculation"]
                    )
                    calculations.append(pb)
                    peer = peer_pb if peer_pb is not None else 0.0
                    if peer and pb.value > peer:
                        cmp_text = f"高于同业 PB {peer:.1f}x"
                    elif peer:
                        cmp_text = f"低于同业 PB {peer:.1f}x"
                    else:
                        cmp_text = "同业比较不可用"
                    claims.append(
                        Claim(
                            id=f"claim_{uuid4().hex[:10]}",
                            text=f"{entity} 当前 PB 为 {pb.value:.2f}x，{cmp_text}",
                            evidence_ids=source_ids
                            + ([peer_pb_evid] if peer_pb_evid else []),
                            calculation_ids=[pb.id],
                            confidence=0.85,
                            claim_type="numeric",
                        )
                    )
                else:
                    warnings.append(f"pb_calc_failed:{pb_res.error}")

        if not calculations:
            bits = []
            ids = list(evidence_ids or [])
            if eps is not None:
                bits.append(f"EPS={eps:.4f}")
                if eps_evid:
                    ids.append(eps_evid)
            if bps is not None:
                bits.append(f"BPS={bps:.4f}")
                if bps_evid:
                    ids.append(bps_evid)
            err = "缺少市场价格数据" if price is None else "未生成估值结果"
            if eps is not None or bps is not None:
                return TaskResult(
                    task_id=task.id,
                    success=True,
                    claims=[
                        Claim(
                            id=f"claim_{uuid4().hex[:10]}",
                            text=(
                                f"{entity} 估值部分完成：缺少股价，"
                                f"仅有 {', '.join(bits) or '有限财务字段'}，"
                                "PE/PB 暂不可计算"
                            ),
                            evidence_ids=sorted(set(ids)),
                            confidence=0.4,
                            claim_type="text",
                        )
                    ],
                    warnings=warnings
                    + [
                        "extract_insufficient_valuation",
                        "error_code:missing_fact",
                        "partial_valuation",
                    ],
                )
            return TaskResult(
                task_id=task.id,
                success=False,
                error=err,
                warnings=warnings
                + ["extract_insufficient_valuation", "error_code:missing_fact"],
            )

        return TaskResult(
            task_id=task.id,
            success=True,
            evidence=[],
            calculations=calculations,
            claims=claims,
            warnings=warnings,
        )
