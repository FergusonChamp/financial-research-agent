"""定性 Analysis Executor：综合已有 Evidence/Claim，不走估值路径。"""

from __future__ import annotations

from uuid import uuid4

from agent_base.agent_core.context import RunContext

from financial_agent.evidence.schemas import Claim, Evidence, ResearchTask, TaskResult


class AnalysisExecutor:
    """基于 Ledger 做轻量定性综合；禁止编造数字。"""

    async def execute(
        self,
        task: ResearchTask,
        *,
        ctx: RunContext,
        entity: str,
        ticker: str | None = None,
        evidence_ids: list[str] | None = None,
        evidence: list[Evidence] | None = None,
        claims: list[Claim] | None = None,
    ) -> TaskResult:
        _ = ctx, ticker
        ledger = list(evidence or [])
        prior_claims = list(claims or [])
        if not ledger and not prior_claims:
            return TaskResult(
                task_id=task.id,
                success=False,
                error="缺少 Evidence/Claim，无法做定性分析",
                warnings=["extract_failed", "error_code:missing_fact"],
            )

        snippets: list[str] = []
        used_ev: list[str] = []
        for ev in ledger[:5]:
            text = (ev.content or "").strip()
            if not text:
                continue
            snippets.append(f"《{ev.document}》：{text[:160]}")
            used_ev.append(ev.id)
        if not used_ev and evidence_ids:
            used_ev = list(evidence_ids)[:5]

        goal = (task.goal or "综合分析").strip()
        if snippets:
            body = "；".join(snippets)
            claim_text = f"围绕「{goal}」的证据摘要 — {body}"
            meta_source = "analysis_from_evidence"
        else:
            claim_bits = [c.text for c in prior_claims[:5] if c.text]
            body = "；".join(claim_bits) if claim_bits else "（仅有既有 Claim，无新正文摘录）"
            claim_text = f"围绕「{goal}」的证据摘要 — {body}"
            meta_source = "analysis_from_claims_only"

        claim = Claim(
            id=f"claim_{uuid4().hex[:10]}",
            text=claim_text,
            evidence_ids=used_ev,
            claim_type="text",
            metadata={"source": meta_source},
        )
        return TaskResult(
            task_id=task.id,
            success=True,
            claims=[claim],
            evidence_ids=used_ev,
        )
