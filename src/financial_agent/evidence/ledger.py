"""统一 Evidence Ledger：报告生成的唯一事实入口。"""

from __future__ import annotations

from financial_agent.evidence.fact_table import FactTable, build_fact_table
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    PeerComparisonMatrix,
    TaskResult,
)


class EvidenceLedger:
    """归并 Evidence / Calculation / Claim / PeerMatrix，并同步 FactTable。"""

    def __init__(self) -> None:
        self.evidence: dict[str, Evidence] = {}
        self.calculations: dict[str, CalculationResult] = {}
        self.claims: dict[str, Claim] = {}
        self.peer_matrices: dict[str, PeerComparisonMatrix] = {}
        self.fact_table = FactTable()

    def _sync_facts(self) -> None:
        self.fact_table = build_fact_table(
            evidence=self.list_evidence(),
            calculations=self.list_calculations(),
        )

    def merge_task_result(self, result: TaskResult) -> None:
        for item in result.evidence:
            self.evidence[item.id] = item
        for item in result.calculations:
            self.calculations[item.id] = item
        for item in result.claims:
            self.claims[item.id] = item
        for item in result.peer_matrices:
            self.peer_matrices[item.id] = item
        self._sync_facts()

    def add_evidence(self, items: list[Evidence]) -> None:
        for item in items:
            self.evidence[item.id] = item
        if items:
            self._sync_facts()

    def add_calculations(self, items: list[CalculationResult]) -> None:
        for item in items:
            self.calculations[item.id] = item
        if items:
            self._sync_facts()

    def add_claims(self, items: list[Claim]) -> None:
        for item in items:
            self.claims[item.id] = item

    def add_peer_matrices(self, items: list[PeerComparisonMatrix]) -> None:
        for item in items:
            self.peer_matrices[item.id] = item

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        return self.evidence.get(evidence_id)

    def get_calculation(self, calculation_id: str) -> CalculationResult | None:
        return self.calculations.get(calculation_id)

    def list_evidence(self) -> list[Evidence]:
        return list(self.evidence.values())

    def list_calculations(self) -> list[CalculationResult]:
        return list(self.calculations.values())

    def list_claims(self) -> list[Claim]:
        return list(self.claims.values())

    def list_peer_matrices(self) -> list[PeerComparisonMatrix]:
        return list(self.peer_matrices.values())

    def evidence_summaries(self, *, max_chars: int = 240) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for item in self.evidence.values():
            content = item.content
            if len(content) > max_chars:
                content = content[: max_chars - 3] + "..."
            out.append(
                {
                    "id": item.id,
                    "document": item.document,
                    "date": item.date or "",
                    "period": item.period or "",
                    "content": content,
                }
            )
        return out

    def to_state_payload(self) -> dict[str, list]:
        facts_payload = self.fact_table.to_state_payload()
        return {
            "evidence_ledger": [e.model_dump() for e in self.list_evidence()],
            "calculations": [c.model_dump() for c in self.list_calculations()],
            "claims": [c.model_dump() for c in self.list_claims()],
            "peer_matrices": [m.model_dump() for m in self.list_peer_matrices()],
            "facts": facts_payload.get("facts") or [],
            "fact_conflicts": facts_payload.get("conflicts") or [],
        }
