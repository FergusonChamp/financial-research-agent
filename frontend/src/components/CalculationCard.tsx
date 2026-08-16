import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CalculationDTO } from "../types";
import { useWorkspaceStore } from "../store/workspaceStore";
import "./CalculationCard.css";

function formatResult(calc: CalculationDTO) {
  if (calc.result == null) return "—";
  const n = Number(calc.result);
  if (Number.isNaN(n)) return String(calc.result);
  if (Math.abs(n) < 1 && calc.unit.includes("%")) {
    return `${(n * 100).toFixed(1)}%`;
  }
  if (Math.abs(n) < 2 && /cagr|growth|rate/i.test(calc.metric || calc.name)) {
    return `${(n * 100).toFixed(1)}%`;
  }
  return `${n.toLocaleString(undefined, { maximumFractionDigits: 2 })}${calc.unit ? ` ${calc.unit}` : ""}`;
}

export function CalculationCard({ calc }: { calc: CalculationDTO }) {
  const selection = useWorkspaceStore((s) => s.selection);
  const selectCalculation = useWorkspaceStore((s) => s.selectCalculation);
  const selectEvidence = useWorkspaceStore((s) => s.selectEvidence);
  const selectClaim = useWorkspaceStore((s) => s.selectClaim);
  const active = selection.calculationId === calc.id;

  const chartData = calc.inputs
    .filter((i) => typeof i.value === "number")
    .map((i) => ({ name: i.label, value: Number(i.value) }));

  return (
    <article
      className={`calc-card ${active ? "selected" : ""}`}
      onClick={() => selectCalculation(calc.id)}
    >
      <div className="calc-head">
        <div>
          <div className="calc-name">{calc.name || calc.metric}</div>
          <div className="muted mono" style={{ fontSize: 11 }}>
            {calc.id}
          </div>
        </div>
        <div className={`calc-result ${calc.trend === "down" ? "red" : "green"}`}>
          <span className="arrow">{calc.trend === "down" ? "↓" : "↑"}</span>
          {formatResult(calc)}
        </div>
      </div>

      <div className="kpi-rows">
        {calc.inputs.map((row) => (
          <div key={row.label} className="kpi-row">
            <span>{row.label}</span>
            <span className="mono">{String(row.value)}</span>
          </div>
        ))}
      </div>

      {chartData.length >= 2 ? (
        <div className="calc-chart">
          <ResponsiveContainer width="100%" height={80}>
            <BarChart data={chartData}>
              <XAxis dataKey="name" tick={{ fill: "#6b7c99", fontSize: 10 }} axisLine={false} tickLine={false} />
              <YAxis hide />
              <Tooltip
                contentStyle={{
                  background: "#0d1524",
                  border: "1px solid #334463",
                  fontSize: 11,
                }}
              />
              <Bar dataKey="value" fill="#e11d2e" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : null}

      <div className="formula mono">
        <span className="k">Formula</span>
        {calc.formula || "—"}
      </div>

      <div className="calc-links">
        {calc.evidence_ids.map((id) => (
          <button
            key={id}
            type="button"
            className="link-chip"
            onClick={(e) => {
              e.stopPropagation();
              selectEvidence(id);
            }}
          >
            Evidence:{id}
          </button>
        ))}
        {calc.claim_ids.map((id) => (
          <button
            key={id}
            type="button"
            className="link-chip"
            onClick={(e) => {
              e.stopPropagation();
              selectClaim(id);
            }}
          >
            Claim:{id}
          </button>
        ))}
      </div>
    </article>
  );
}
