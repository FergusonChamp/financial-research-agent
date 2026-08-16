"""一次性脚本：从 KB 抽取证据生成 generated_rag_questions.json。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langgraph_rag.experiments.dataset_builder import (  # noqa: E402
    ExperimentCase,
    ExperimentDataset,
    audit_knowledge_base,
    extract_evidence_snippet,
    save_experiment_dataset,
    validate_dataset_balance,
)

kb = ROOT / "data" / "knowledge_base" / "langgraph"

SPECS: list[tuple[str, str, list[str], str, str, int]] = [
    ("001", "What is LangGraph?", ["concepts/overview.md"], "concept", "easy", 350),
    (
        "002",
        "What is StateGraph in LangGraph?",
        ["concepts/graph-api.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "003",
        "What is a checkpointer in LangGraph?",
        ["how_to/checkpointers.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "004",
        "What is a LangGraph store used for?",
        ["how_to/stores.md"],
        "concept",
        "easy",
        350,
    ),
    ("005", "What is Pregel in LangGraph?", ["concepts/pregel.md"], "concept", "easy", 350),
    (
        "006",
        "What is the Functional API in LangGraph?",
        ["concepts/functional-api.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "007",
        "What are workflows versus agents in LangGraph?",
        ["concepts/workflows-agents.md"],
        "concept",
        "easy",
        350,
    ),
    ("008", "How do I install LangGraph?", ["tutorials/install.md"], "lookup", "easy", 250),
    (
        "009",
        "What is durable execution related to in LangGraph docs?",
        ["concepts/durable-execution.md"],
        "concept",
        "easy",
        300,
    ),
    (
        "010",
        "What is an interrupt in LangGraph?",
        ["how_to/interrupts.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "011",
        "What is short-term memory in LangGraph?",
        ["how_to/add-memory.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "012",
        "What is time travel in LangGraph?",
        ["how_to/use-time-travel.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "013",
        "What is a subgraph in LangGraph?",
        ["how_to/use-subgraphs.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "014",
        "What does GRAPH_RECURSION_LIMIT mean?",
        ["faq/errors/GRAPH_RECURSION_LIMIT.md"],
        "lookup",
        "easy",
        350,
    ),
    (
        "015",
        "What does MISSING_CHECKPOINTER mean?",
        ["faq/errors/MISSING_CHECKPOINTER.md"],
        "lookup",
        "easy",
        350,
    ),
    (
        "016",
        "What is event streaming in LangGraph?",
        ["how_to/event-streaming.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "017",
        "What core benefits does LangGraph provide?",
        ["concepts/overview.md"],
        "concept",
        "easy",
        400,
    ),
    (
        "018",
        "What is thinking in LangGraph about?",
        ["concepts/thinking-in-langgraph.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "019",
        "What file configures a LangGraph application structure?",
        ["how_to/application-structure.md"],
        "lookup",
        "easy",
        300,
    ),
    (
        "020",
        "What is observability used for with LangGraph?",
        ["how_to/observability.md"],
        "concept",
        "easy",
        350,
    ),
    (
        "021",
        "How do checkpointers and stores differ for persistence?",
        ["concepts/persistence.md", "how_to/checkpointers.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "022",
        "How does checkpointing work with persistence?",
        ["concepts/persistence.md", "how_to/checkpointers.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "023",
        "How do interrupts enable human-in-the-loop with persistence?",
        ["how_to/interrupts.md", "concepts/persistence.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "024",
        "How do I add short-term and long-term memory?",
        ["how_to/add-memory.md", "concepts/persistence.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "025",
        "When should I choose Graph API versus Functional API?",
        ["concepts/choosing-apis.md", "concepts/graph-api.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "026",
        "How does streaming relate to updates and values modes?",
        ["how_to/streaming.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "027",
        "How do subgraphs help build multi-agent systems?",
        ["how_to/use-subgraphs.md", "concepts/graph-api.md"],
        "relationship",
        "medium",
        400,
    ),
    (
        "028",
        "How does time travel use checkpoints to replay or fork?",
        ["how_to/use-time-travel.md", "how_to/checkpointers.md"],
        "relationship",
        "medium",
        450,
    ),
    (
        "029",
        "How does fault tolerance use retries in LangGraph?",
        ["concepts/fault-tolerance.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "030",
        "How does Pregel relate to compiling a StateGraph?",
        ["concepts/pregel.md", "concepts/graph-api.md"],
        "relationship",
        "medium",
        400,
    ),
    (
        "031",
        "What happens when interrupt() is called inside a node?",
        ["how_to/interrupts.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "032",
        "How do stores complement checkpointers across threads?",
        ["how_to/stores.md", "concepts/persistence.md"],
        "relationship",
        "medium",
        400,
    ),
    (
        "033",
        "How do I get started quickly with a LangGraph calculator agent?",
        ["tutorials/quickstart.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "034",
        "What patterns does the agentic RAG tutorial build?",
        ["tutorials/agentic-rag.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "035",
        "How does backward compatibility relate to persisted graph state?",
        ["reference/backward-compatibility.md", "concepts/persistence.md"],
        "relationship",
        "medium",
        400,
    ),
    (
        "036",
        "What causes INVALID_CHAT_HISTORY errors?",
        ["faq/errors/INVALID_CHAT_HISTORY.md"],
        "lookup",
        "medium",
        350,
    ),
    (
        "037",
        "What is INVALID_CONCURRENT_GRAPH_UPDATE about?",
        ["faq/errors/INVALID_CONCURRENT_GRAPH_UPDATE.md"],
        "lookup",
        "medium",
        350,
    ),
    (
        "038",
        "How does use-graph-api guide cover sequences and branches?",
        ["how_to/use-graph-api.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "039",
        "How does the Functional API how-to add persistence features?",
        ["how_to/use-functional-api.md", "concepts/functional-api.md"],
        "relationship",
        "medium",
        400,
    ),
    (
        "040",
        "What common error codes does the FAQ list for LangGraph?",
        ["faq/common-errors.md"],
        "lookup",
        "medium",
        400,
    ),
    (
        "041",
        "What JSON-serializable value can interrupt accept and how is it resumed with Command?",
        ["how_to/interrupts.md"],
        "lookup",
        "hard",
        500,
    ),
    (
        "042",
        "How do thread_id, checkpointers, and interrupt payloads interact for HITL?",
        ["how_to/interrupts.md", "how_to/checkpointers.md", "concepts/persistence.md"],
        "multi_doc",
        "hard",
        550,
    ),
    (
        "043",
        "Compare checkpointer vs store scope, memory type, and access patterns.",
        ["concepts/persistence.md", "how_to/stores.md", "how_to/checkpointers.md"],
        "multi_doc",
        "hard",
        550,
    ),
    (
        "044",
        "How do replay and fork time-travel differ when using checkpoints?",
        ["how_to/use-time-travel.md", "how_to/checkpointers.md"],
        "multi_doc",
        "hard",
        500,
    ),
    (
        "045",
        "How do nodes, state, and edges compose a LangGraph workflow?",
        ["concepts/graph-api.md", "concepts/thinking-in-langgraph.md"],
        "multi_doc",
        "hard",
        500,
    ),
    (
        "046",
        "How should retries, timeouts, and error handlers compose for fault tolerance?",
        ["concepts/fault-tolerance.md"],
        "lookup",
        "hard",
        450,
    ),
    (
        "047",
        "How do event streaming projections differ from classic stream modes?",
        ["how_to/event-streaming.md", "how_to/streaming.md"],
        "multi_doc",
        "hard",
        500,
    ),
    (
        "048",
        "How do Graph API and Functional API share runtime while differing in style?",
        [
            "concepts/choosing-apis.md",
            "concepts/functional-api.md",
            "concepts/graph-api.md",
        ],
        "multi_doc",
        "hard",
        550,
    ),
    (
        "049",
        "What is the capital of Mars according to LangGraph?",
        [],
        "negative",
        "negative",
        0,
    ),
    (
        "050",
        "How do I configure Kubernetes Ingress TLS for a Django Celery worker in LangGraph?",
        [],
        "negative",
        "negative",
        0,
    ),
    (
        "051",
        "What is LangGraph official pricing for GPT-5 enterprise seats?",
        [],
        "negative",
        "negative",
        0,
    ),
]


def main() -> None:
    print(json.dumps(audit_knowledge_base(kb), indent=2, ensure_ascii=False)[:600])
    cases: list[ExperimentCase] = []
    for case_id, question, sources, category, difficulty, max_chars in SPECS:
        if difficulty == "negative":
            ref = (
                "This question is outside the LangGraph knowledge base; "
                "no supporting documentation is available in "
                "data/knowledge_base/langgraph."
            )
            expected = []
        else:
            per = max(max_chars // max(len(sources), 1), 80)
            snippets = [
                extract_evidence_snippet(kb, src, max_chars=per) for src in sources
            ]
            ref = " ".join(snippets)
            if len(ref) < 40:
                raise SystemExit(f"weak evidence for {case_id}: {sources}")
            expected = sources
        cases.append(
            ExperimentCase(
                id=case_id,
                question=question,
                reference_answer=ref,
                expected_sources=expected,
                category=category,  # type: ignore[arg-type]
                difficulty=difficulty,  # type: ignore[arg-type]
            )
        )
    ds = ExperimentDataset(dataset_name="langgraph_rag_eval", cases=cases)
    print("stats", ds.stats())
    print("warnings", validate_dataset_balance(ds))
    path = save_experiment_dataset(
        ds, ROOT / "data" / "evaluation" / "generated_rag_questions.json"
    )
    print("wrote", path, "cases", len(cases))


if __name__ == "__main__":
    main()
