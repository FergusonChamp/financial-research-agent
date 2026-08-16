"""FactTable：数字事实的单一索引层（SSOT）。"""

from __future__ import annotations

from typing import Any, Iterable
from uuid import uuid4

from pydantic import BaseModel, Field

from financial_agent.evidence.facts import FACT_TO_META, FinancialFact
from financial_agent.evidence.schemas import CalculationResult, Evidence


def _normalize_metric(raw: str) -> str | None:
    """惰性导入，避免 evidence ↔ executor 循环依赖。"""
    from financial_agent.executor.capabilities import normalize_metric

    return normalize_metric(raw)


class FactRecord(BaseModel):
    fact_id: str
    ticker: str
    company: str = ""
    metric: str
    period: str = ""
    value: float
    unit: str = ""
    currency: str = "CNY"
    report_type: str = "annual"
    consolidation: str = "consolidated"
    provider: str = ""
    source_evidence_id: str | None = None
    calculation_id: str | None = None
    provenance: str = "provider"  # provider | calc_derived
    as_of: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _fact_key(
    ticker: str,
    metric: str,
    period: str,
    *,
    unit: str = "",
    report_type: str = "annual",
    consolidation: str = "consolidated",
) -> str:
    return "|".join(
        [
            str(ticker or "").zfill(6) if ticker else "",
            str(metric or ""),
            str(period or ""),
            str(unit or ""),
            str(report_type or "annual"),
            str(consolidation or "consolidated"),
        ]
    )


_PROVIDER_PRIORITY = {
    "akshare": 30,
    "tushare": 28,
    "cninfo": 20,
    "tavily": 15,
    "peer_universe": 10,
    "calc": 40,
}


class FactTable:
    """按 (ticker, metric, period, ...) 索引；冲突保留审计，不静默覆盖高优先级值。"""

    def __init__(self) -> None:
        self._by_key: dict[str, FactRecord] = {}
        self._conflicts: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._by_key)

    def list_facts(self) -> list[FactRecord]:
        return list(self._by_key.values())

    def conflicts(self) -> list[dict[str, Any]]:
        return list(self._conflicts)

    def all_values(self) -> set[float]:
        values: set[float] = set()
        for fact in self._by_key.values():
            values.add(round(float(fact.value), 4))
            # 百分比展示兼容
            values.add(round(float(fact.value) * 100.0, 2))
        return values

    def upsert(self, record: FactRecord) -> FactRecord:
        key = _fact_key(
            record.ticker,
            record.metric,
            record.period,
            unit=record.unit,
            report_type=record.report_type,
            consolidation=record.consolidation,
        )
        existing = self._by_key.get(key)
        if existing is None:
            self._by_key[key] = record
            return record
        if abs(float(existing.value) - float(record.value)) <= max(
            0.05, abs(float(existing.value)) * 0.01
        ):
            # 同值：补齐 lineage
            merged = existing.model_copy(
                update={
                    "source_evidence_id": existing.source_evidence_id
                    or record.source_evidence_id,
                    "calculation_id": existing.calculation_id or record.calculation_id,
                }
            )
            self._by_key[key] = merged
            return merged
        old_pri = _PROVIDER_PRIORITY.get(str(existing.provider), 0)
        new_pri = _PROVIDER_PRIORITY.get(str(record.provider), 0)
        self._conflicts.append(
            {
                "key": key,
                "kept": existing.model_dump(),
                "rejected": record.model_dump(),
                "reason": "value_conflict",
            }
        )
        if new_pri > old_pri:
            self._by_key[key] = record
            return record
        return existing

    def upsert_financial_fact(self, fact: FinancialFact) -> FactRecord:
        metric = _normalize_metric(fact.field) or FACT_TO_META.get(fact.field, fact.field)
        raw_ticker = str(fact.ticker or "").strip()
        # 空 ticker 不得 zfill 成 000000，否则会污染主体匹配
        ticker = raw_ticker.zfill(6) if raw_ticker else ""
        return self.upsert(
            FactRecord(
                fact_id=fact.id or f"fact_{uuid4().hex[:10]}",
                ticker=ticker,
                company=fact.company,
                metric=str(metric),
                period=str(fact.period or ""),
                value=float(fact.value),
                unit=fact.unit,
                currency=fact.currency,
                report_type=fact.report_type,
                consolidation=fact.consolidation,
                provider=fact.provider,
                source_evidence_id=fact.source_evidence_id,
                provenance="provider",
                as_of=fact.as_of,
                metadata=dict(fact.metadata or {}),
            )
        )

    def ingest_evidence(self, evidence: Iterable[Evidence]) -> int:
        count = 0
        structured_keys = (
            "revenue",
            "net_profit",
            "gross_profit",
            "equity",
            "total_assets",
            "total_liabilities",
            "operating_cash_flow",
            "investing_cash_flow",
            "eps",
            "book_value_per_share",
            "price",
            "pe",
            "pb",
            "gross_margin",
            "roe",
            "roa",
        )
        for item in evidence:
            meta = dict(item.metadata or {})
            ticker = str(
                meta.get("subject_ticker")
                or meta.get("peer_ticker")
                or meta.get("ticker")
                or ""
            )
            company = str(
                meta.get("subject_company")
                or meta.get("peer_name")
                or meta.get("company")
                or ""
            )
            period = str(item.period or meta.get("period") or "")
            provider = str(meta.get("provider") or "")
            for key in structured_keys:
                if meta.get(key) is None:
                    continue
                try:
                    value = float(meta[key])
                except (TypeError, ValueError):
                    continue
                metric = _normalize_metric(key) or key
                unit = (
                    "%"
                    if metric in {"gross_margin", "roe", "roa", "net_margin"}
                    else (
                        "元"
                        if metric in {"eps", "book_value_per_share", "price"}
                        else (
                            "x"
                            if metric in {"pe", "pb", "peer_pe", "peer_pb"}
                            else "亿元"
                        )
                    )
                )
                self.upsert(
                    FactRecord(
                        fact_id=f"fact_{uuid4().hex[:10]}",
                        ticker=ticker.zfill(6) if ticker else "",
                        company=company,
                        metric=metric,
                        period=period,
                        value=value,
                        unit=unit,
                        provider=provider,
                        source_evidence_id=item.id,
                        provenance="provider",
                    )
                )
                count += 1
            for fact in meta.get("facts") or []:
                if not isinstance(fact, dict) or fact.get("value") is None:
                    continue
                try:
                    ff = FinancialFact.model_validate(
                        {
                            **fact,
                            "id": fact.get("id") or f"fact_{uuid4().hex[:10]}",
                            "ticker": fact.get("ticker") or ticker,
                            "company": fact.get("company") or company,
                            "source_evidence_id": fact.get("source_evidence_id")
                            or item.id,
                        }
                    )
                except Exception:  # noqa: BLE001
                    continue
                self.upsert_financial_fact(ff)
                count += 1
        return count

    def ingest_calculations(self, calculations: Iterable[CalculationResult]) -> int:
        count = 0
        for calc in calculations:
            meta = dict(calc.metadata or {})
            ticker = str(meta.get("ticker") or "")
            company = str(meta.get("company") or "")
            self.upsert(
                FactRecord(
                    fact_id=f"fact_calc_{calc.id}",
                    ticker=ticker.zfill(6) if ticker else "",
                    company=company,
                    metric=str(calc.metric),
                    period=str(calc.period or ""),
                    value=float(calc.value),
                    unit=calc.unit or "ratio",
                    currency=calc.currency or "CNY",
                    provider="calc",
                    source_evidence_id=(calc.source_evidence_ids or [None])[0],
                    calculation_id=calc.id,
                    provenance="calc_derived",
                    metadata={"inputs": dict(calc.inputs or {})},
                )
            )
            count += 1
            for key, value in (calc.inputs or {}).items():
                if not isinstance(value, (int, float)):
                    continue
                metric = _normalize_metric(str(key)) or str(key)
                if metric in {"current", "previous", "start_value", "end_value", "years"}:
                    continue
                self.upsert(
                    FactRecord(
                        fact_id=f"fact_in_{calc.id}_{metric}",
                        ticker=ticker.zfill(6) if ticker else "",
                        company=company,
                        metric=metric,
                        period=str(calc.period or ""),
                        value=float(value),
                        unit="",
                        provider="calc",
                        calculation_id=calc.id,
                        provenance="calc_derived",
                    )
                )
                count += 1
        return count

    def to_state_payload(self) -> dict[str, Any]:
        return {
            "facts": [f.model_dump() for f in self.list_facts()],
            "conflicts": self.conflicts(),
        }


def build_fact_table(
    *,
    evidence: Iterable[Evidence] | None = None,
    calculations: Iterable[CalculationResult] | None = None,
) -> FactTable:
    table = FactTable()
    if evidence:
        table.ingest_evidence(evidence)
    if calculations:
        table.ingest_calculations(calculations)
    return table
