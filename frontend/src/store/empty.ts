/** Zustand 选择器稳定空引用，避免 `|| []` 每次新建数组触发无限重渲染。 */
import type {
  CalculationDTO,
  ClaimDTO,
  EvidenceDTO,
  GraphEdge,
  GraphNode,
  PlanTask,
  TimelineEvent,
} from "../types";

export const EMPTY_NODES: GraphNode[] = [];
export const EMPTY_EDGES: GraphEdge[] = [];
export const EMPTY_TASKS: PlanTask[] = [];
export const EMPTY_EVIDENCE: EvidenceDTO[] = [];
export const EMPTY_CALCS: CalculationDTO[] = [];
export const EMPTY_CLAIMS: ClaimDTO[] = [];
export const EMPTY_TIMELINE: TimelineEvent[] = [];
