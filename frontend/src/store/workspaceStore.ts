import { create } from "zustand";
import type {
  BottomTab,
  GraphNode,
  ResearchSnapshot,
  SelectionState,
} from "../types";

interface WorkspaceState {
  researchId: string | null;
  snapshot: ResearchSnapshot | null;
  bottomTab: BottomTab;
  selection: SelectionState;
  selectedNodeId: string | null;
  error: string | null;
  setBottomTab: (tab: BottomTab) => void;
  setSnapshot: (snap: ResearchSnapshot) => void;
  setResearchId: (id: string | null) => void;
  setError: (msg: string | null) => void;
  selectNode: (nodeId: string | null) => void;
  selectClaim: (claimId: string | null) => void;
  selectEvidence: (evidenceId: string | null) => void;
  selectCalculation: (calculationId: string | null) => void;
  selectSection: (sectionId: string | null) => void;
  clearSelection: () => void;
  applyEvent: (event: Record<string, unknown>) => void;
  selectedNode: () => GraphNode | null;
}

function linkFromClaim(snap: ResearchSnapshot, claimId: string): SelectionState {
  const claim = snap.claims.find((c) => c.id === claimId);
  if (!claim) return { claimId };
  return {
    claimId,
    evidenceId: claim.evidence_ids[0] || null,
    calculationId: claim.calculation_ids[0] || null,
    sectionId: claim.section_id || null,
  };
}

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  researchId: null,
  snapshot: null,
  bottomTab: "evidence",
  selection: {},
  selectedNodeId: null,
  error: null,

  setBottomTab: (tab) => set({ bottomTab: tab }),
  setSnapshot: (snap) => set({ snapshot: snap, researchId: snap.research_id }),
  setResearchId: (id) => set({ researchId: id }),
  setError: (msg) => set({ error: msg }),
  selectNode: (nodeId) => set({ selectedNodeId: nodeId, selection: { ...get().selection, nodeId } }),

  selectClaim: (claimId) => {
    const snap = get().snapshot;
    if (!claimId || !snap) {
      set({ selection: { ...get().selection, claimId } });
      return;
    }
    const linked = linkFromClaim(snap, claimId);
    set({
      selection: linked,
      bottomTab: linked.evidenceId
        ? "evidence"
        : linked.calculationId
          ? "calculation"
          : get().bottomTab,
    });
  },

  selectEvidence: (evidenceId) => {
    const snap = get().snapshot;
    const claimId =
      (evidenceId && snap?.indexes?.evidence_to_claims?.[evidenceId]?.[0]) ||
      get().selection.claimId ||
      null;
    let calculationId = get().selection.calculationId || null;
    if (claimId && snap) {
      const claim = snap.claims.find((c) => c.id === claimId);
      calculationId = claim?.calculation_ids[0] || calculationId;
    }
    set({
      selection: {
        ...get().selection,
        evidenceId,
        claimId,
        calculationId,
      },
      bottomTab: "evidence",
    });
  },

  selectCalculation: (calculationId) => {
    const snap = get().snapshot;
    const claimId =
      (calculationId && snap?.indexes?.calculation_to_claims?.[calculationId]?.[0]) ||
      get().selection.claimId ||
      null;
    let evidenceId = get().selection.evidenceId || null;
    if (calculationId && snap) {
      const calc = snap.calculations.find((c) => c.id === calculationId);
      evidenceId = calc?.evidence_ids[0] || evidenceId;
    }
    set({
      selection: {
        ...get().selection,
        calculationId,
        claimId,
        evidenceId,
      },
      bottomTab: "calculation",
    });
  },

  selectSection: (sectionId) => {
    set({
      selection: { ...get().selection, sectionId },
    });
  },

  clearSelection: () => set({ selection: {}, selectedNodeId: null }),

  applyEvent: (event) => {
    const type = String(event.type || "");
    if (type === "snapshot" || type === "done" || type === "node_end") {
      const snap = event.snapshot as ResearchSnapshot | undefined;
      if (snap) set({ snapshot: snap, researchId: snap.research_id, error: null });
    }
    if (type === "error") {
      const snap = event.snapshot as ResearchSnapshot | undefined;
      if (snap) set({ snapshot: snap });
      set({ error: String(event.message || "error") });
    }
  },

  selectedNode: () => {
    const { snapshot, selectedNodeId } = get();
    if (!snapshot || !selectedNodeId) return null;
    return snapshot.graph.nodes.find((n) => n.id === selectedNodeId) || null;
  },
}));
