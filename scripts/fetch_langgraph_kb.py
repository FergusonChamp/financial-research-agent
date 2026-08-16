"""一次性脚本：从 docs.langchain.com 拉取 LangGraph Python 文档到 knowledge_base。"""

from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "knowledge_base" / "langgraph"
LOCAL_RAG = ROOT / "data" / "langgraph" / "examples" / "rag"
BASE_URL = "https://docs.langchain.com/oss/python/langgraph"
# GitHub 镜像（网络不稳定时优先 / 回退）
JSDELIVR = "https://cdn.jsdelivr.net/gh/langchain-ai/docs@main"
GHPROXY_RAW = (
    "https://ghproxy.net/https://raw.githubusercontent.com/"
    "langchain-ai/docs/main"
)

# category -> list of slugs (path relative to langgraph docs root)
DOC_MAP: dict[str, list[str]] = {
    "concepts": [
        "overview",
        "thinking-in-langgraph",
        "choosing-apis",
        "persistence",
        "pregel",
        "workflows-agents",
        "fault-tolerance",
        "durable-execution",
        "graph-api",
        "functional-api",
    ],
    "tutorials": [
        "quickstart",
        "install",
        "agentic-rag",
        "sql-agent",
    ],
    "how_to": [
        "add-memory",
        "checkpointers",
        "stores",
        "interrupts",
        "streaming",
        "event-streaming",
        "use-subgraphs",
        "use-time-travel",
        "use-graph-api",
        "use-functional-api",
        "observability",
        "application-structure",
        "test",
        "local-server",
    ],
    "reference": [
        "changelog-py",
        "backward-compatibility",
    ],
    "faq": [
        "common-errors",
    ],
    "faq/errors": [
        "errors/GRAPH_RECURSION_LIMIT",
        "errors/INVALID_CHAT_HISTORY",
        "errors/INVALID_CONCURRENT_GRAPH_UPDATE",
        "errors/INVALID_GRAPH_NODE_RETURN_VALUE",
        "errors/MISSING_CHECKPOINTER",
        "errors/MULTIPLE_SUBGRAPHS",
    ],
}

# examples 中复用官方正文（与 how_to/concepts 允许少量重叠）
EXAMPLE_DOCS: dict[str, list[str]] = {
    "examples/memory": ["add-memory"],
    "examples/persistence": ["persistence", "checkpointers", "stores"],
    "examples/human-in-the-loop": ["interrupts", "use-time-travel"],
}

CATEGORY_PURPOSE = {
    "concepts": "概念/架构：理解 LangGraph 是什么、核心抽象与何时使用",
    "tutorials": "教程：端到端上手路径（安装、quickstart、典型场景）",
    "how_to": "操作指南：如何实现 memory、streaming、HITL 等能力",
    "reference": "参考：版本变更、兼容性与 API 索引导航",
    "faq": "FAQ：常见错误与排障",
    "faq/errors": "FAQ 错误码：具体 lc_error_code 说明",
    "examples/rag": "示例：高价值 RAG 模式 notebook",
    "examples/memory": "示例：Memory 实践 walkthrough",
    "examples/persistence": "示例：Persistence / checkpointer / store 实践",
    "examples/human-in-the-loop": "示例：HITL interrupt 与 time-travel 实践",
}


def _slug_to_github_paths(slug: str) -> list[str]:
    """将 docs slug 映射为 GitHub docs 仓库内路径（用于镜像回退）。"""
    if slug == "common-errors":
        return ["src/oss/common-errors.mdx"]
    if slug.startswith("errors/"):
        return [f"src/oss/langgraph/{slug}.mdx"]
    return [f"src/oss/langgraph/{slug}.mdx"]


def download(
    url: str, dest: Path, timeout: int = 60, slug: str | None = None
) -> dict:
    """下载单个文件；docs 站点失败时回退 GitHub 镜像（jsDelivr / ghproxy）。"""
    entry = {
        "relative_path": str(dest.relative_to(KB)).replace("\\", "/"),
        "source_url": url,
        "category": str(dest.parent.relative_to(KB)).replace("\\", "/"),
        "status": "ok",
        "bytes": 0,
        "error": None,
    }
    candidates = [url]
    if slug:
        for repo_path in _slug_to_github_paths(slug):
            candidates.append(f"{JSDELIVR}/{repo_path}")
            candidates.append(f"{GHPROXY_RAW}/{repo_path}")

    errors: list[str] = []
    for candidate in candidates:
        try:
            req = urllib.request.Request(
                candidate,
                headers={"User-Agent": "LangGraph-KB-Fetch/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            entry["bytes"] = len(data)
            entry["source_url"] = candidate
            return entry
        except urllib.error.HTTPError as e:
            errors.append(f"{candidate}: HTTP {e.code}")
        except Exception as e:  # noqa: BLE001 — 运维脚本汇总失败即可
            errors.append(f"{candidate}: {type(e).__name__}: {e}")

    entry["status"] = "failed"
    entry["error"] = " | ".join(errors[-3:])
    return entry


def write_api_index() -> dict:
    """写入 API 索引导航页（reference 站无完整 .md 镜像）。"""
    content = """# LangGraph API Reference Index

> 本页为知识库导航页。完整 API 参考位于官方 Reference 站点（HTML），无稳定批量 Markdown 镜像，故不整站爬取。

## Official API Reference

- [LangGraph Python API Reference](https://reference.langchain.com/python/langgraph/)

## Related local documents

- [changelog-py.md](./changelog-py.md) — Python 包变更记录
- [backward-compatibility.md](./backward-compatibility.md) — 向后兼容说明

## Common entry points (from docs)

| Area | Docs path |
|------|-----------|
| Graph API | `/oss/python/langgraph/graph-api` |
| Functional API | `/oss/python/langgraph/functional-api` |
| Persistence | `/oss/python/langgraph/persistence` |
| Checkpointers | `/oss/python/langgraph/checkpointers` |
| Stores | `/oss/python/langgraph/stores` |
| Interrupts | `/oss/python/langgraph/interrupts` |
| Streaming | `/oss/python/langgraph/streaming` |

采集说明：正文类文档已按类别下载到本知识库其他目录；本文件仅作 reference 导航。
"""
    dest = KB / "reference" / "api_index.md"
    dest.write_text(content, encoding="utf-8")
    return {
        "relative_path": "reference/api_index.md",
        "source_url": "https://reference.langchain.com/python/langgraph/",
        "category": "reference",
        "status": "ok",
        "bytes": dest.stat().st_size,
        "error": None,
        "note": "handwritten_index",
    }


def write_example_readme(subdir: str, title: str, body: str) -> dict:
    dest = KB / subdir / "README.md"
    dest.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return {
        "relative_path": str(dest.relative_to(KB)).replace("\\", "/"),
        "source_url": None,
        "category": subdir,
        "status": "ok",
        "bytes": dest.stat().st_size,
        "error": None,
        "note": "curated_readme",
    }


def copy_rag_notebooks() -> list[dict]:
    entries: list[dict] = []
    dest_dir = KB / "examples" / "rag"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not LOCAL_RAG.is_dir():
        return [
            {
                "relative_path": "examples/rag",
                "source_url": str(LOCAL_RAG),
                "category": "examples/rag",
                "status": "failed",
                "bytes": 0,
                "error": "local rag examples directory missing",
            }
        ]
    for nb in sorted(LOCAL_RAG.glob("*.ipynb")):
        # 仅保留有实质内容的 notebook（>50KB，排除空壳）
        if nb.stat().st_size < 50_000:
            continue
        dest = dest_dir / nb.name
        shutil.copy2(nb, dest)
        entries.append(
            {
                "relative_path": str(dest.relative_to(KB)).replace("\\", "/"),
                "source_url": f"local://data/langgraph/examples/rag/{nb.name}",
                "category": "examples/rag",
                "status": "ok",
                "bytes": dest.stat().st_size,
                "error": None,
                "note": "copied_from_local_archive",
            }
        )
    return entries


def main() -> None:
    KB.mkdir(parents=True, exist_ok=True)
    for rel in [
        "concepts",
        "tutorials",
        "how_to",
        "reference",
        "examples/rag",
        "examples/memory",
        "examples/persistence",
        "examples/human-in-the-loop",
        "faq/errors",
    ]:
        (KB / rel).mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    collected_at = datetime.now(timezone.utc).isoformat()

    # 1) 官方文档分类下载
    for category, slugs in DOC_MAP.items():
        for slug in slugs:
            url = f"{BASE_URL}/{slug}.md"
            filename = Path(slug).name + ".md"
            dest = KB / category / filename
            print(f"GET {url} -> {dest.relative_to(KB)}")
            entry = download(url, dest, slug=slug)
            entry["category"] = category
            manifest.append(entry)

    # 2) reference api_index
    manifest.append(write_api_index())

    # 3) examples 官方 walkthrough 下载
    for category, slugs in EXAMPLE_DOCS.items():
        for slug in slugs:
            url = f"{BASE_URL}/{slug}.md"
            dest = KB / category / f"{slug}.md"
            print(f"GET {url} -> {dest.relative_to(KB)}")
            entry = download(url, dest, slug=slug)
            entry["category"] = category
            manifest.append(entry)

    # 4) examples README
    manifest.append(
        write_example_readme(
            "examples/memory",
            "Memory examples",
            "本目录保存 LangGraph Memory 实践 walkthrough（官方 `add-memory` 文档）。\n"
            "场景：会话短期记忆与跨线程长期记忆的落地说明。",
        )
    )
    manifest.append(
        write_example_readme(
            "examples/persistence",
            "Persistence examples",
            "本目录保存 Persistence / Checkpointers / Stores 官方实践文档。\n"
            "场景：断点续跑、故障恢复、跨线程共享知识。",
        )
    )
    manifest.append(
        write_example_readme(
            "examples/human-in-the-loop",
            "Human-in-the-loop examples",
            "本目录保存 Interrupt 与 Time-travel 官方实践文档。\n"
            "场景：人工审批、状态修改后恢复执行。",
        )
    )
    manifest.append(
        write_example_readme(
            "examples/rag",
            "RAG examples",
            "本目录仅保留有实质内容的 LangGraph RAG 相关 notebook"
            "（来自本地归档 `data/langgraph/examples/rag`，排除空壳）。\n"
            "场景：Adaptive RAG / Agentic RAG / CRAG / Self-RAG 等模式参考。",
        )
    )

    # 5) 复制 rag notebooks
    manifest.extend(copy_rag_notebooks())

    # 写 MANIFEST
    ok = [e for e in manifest if e.get("status") == "ok"]
    failed = [e for e in manifest if e.get("status") != "ok"]
    total_bytes = sum(e.get("bytes", 0) for e in ok)

    manifest_doc = {
        "collected_at_utc": collected_at,
        "source_base": BASE_URL,
        "category_purpose": CATEGORY_PURPOSE,
        "totals": {
            "files_ok": len(ok),
            "files_failed": len(failed),
            "bytes": total_bytes,
        },
        "failed": failed,
        "files": manifest,
    }
    manifest_path = KB / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 根 README
    by_cat: dict[str, list[str]] = {}
    for e in ok:
        cat = e.get("category") or "root"
        by_cat.setdefault(cat, []).append(e["relative_path"])

    lines = [
        "# LangGraph Knowledge Base",
        "",
        "模拟研发部门已有的 LangGraph 技术知识资产。",
        "",
        "## Source",
        "",
        f"- Docs base: `{BASE_URL}`",
        f"- Collected at (UTC): `{collected_at}`",
        "- Format: official rendered Markdown (`.md`), plus curated RAG notebooks",
        "",
        "## Layout",
        "",
    ]
    for cat, purpose in CATEGORY_PURPOSE.items():
        lines.append(f"- `{cat}/` — {purpose}")
    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- Files OK: **{len(ok)}**",
            f"- Files failed: **{len(failed)}**",
            f"- Total size: **{total_bytes}** bytes"
            f" (~{total_bytes / 1024 / 1024:.2f} MiB)",
            "",
            "## Exclusions",
            "",
            "- 不包含 `libs` 源码、tests、CI、lock 文件",
            "- 不包含 JS changelog / frontend / LangSmith 平台营销页",
            "- 不把整个 `data/langgraph` monorepo 作为知识库",
            "",
            "## Files by category",
            "",
        ]
    )
    for cat in sorted(by_cat):
        lines.append(f"### {cat}")
        lines.append("")
        for rel in sorted(by_cat[cat]):
            lines.append(f"- `{rel}`")
        lines.append("")
    if failed:
        lines.extend(["## Failed downloads", ""])
        for e in failed:
            lines.append(
                f"- `{e.get('source_url')}` — {e.get('error')}"
            )
        lines.append("")

    readme_path = KB / "README.md"
    readme_path.write_text("\n".join(lines), encoding="utf-8")

    print()
    print(f"OK={len(ok)} FAILED={len(failed)} BYTES={total_bytes}")
    print(f"MANIFEST -> {manifest_path}")
    print(f"README -> {readme_path}")
    if failed:
        print("FAILED:")
        for e in failed:
            print(" ", e.get("source_url"), e.get("error"))


if __name__ == "__main__":
    main()
