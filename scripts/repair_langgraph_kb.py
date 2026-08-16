"""用 GitHub 镜像（jsDelivr）补全/修复 knowledge_base 中失败或错误的文档。"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "knowledge_base" / "langgraph"

# jsDelivr 作为 GitHub raw 镜像
JSDELIVR = "https://cdn.jsdelivr.net/gh/langchain-ai/docs@main"

# 需要从 GitHub 源拉取的文件：本地相对路径 -> 仓库内路径
REPAIR_MAP: dict[str, str] = {
    "concepts/persistence.md": "src/oss/langgraph/persistence.mdx",
    "how_to/streaming.md": "src/oss/langgraph/streaming.mdx",
    "faq/common-errors.md": "src/oss/common-errors.mdx",
    "faq/errors/INVALID_CONCURRENT_GRAPH_UPDATE.md": (
        "src/oss/langgraph/errors/INVALID_CONCURRENT_GRAPH_UPDATE.mdx"
    ),
    # examples 中 persistence 与 concepts 同源，一并校正
    "examples/persistence/persistence.md": "src/oss/langgraph/persistence.mdx",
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


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "LangGraph-KB-Repair/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def write_durable_execution_stub() -> None:
    """官方 durable-execution 已重定向/合并到 persistence，保留索引入口。"""
    dest = KB / "concepts" / "durable-execution.md"
    dest.write_text(
        """# Durable execution

> 官方文档中 `durable-execution` 路径已合并至 Persistence。

请阅读同目录下的 [persistence.md](./persistence.md)。

- Canonical docs: https://docs.langchain.com/oss/python/langgraph/persistence
- Historical path: https://docs.langchain.com/oss/python/langgraph/durable-execution

场景说明：持久化执行（断点续跑、故障恢复）与 Persistence / Checkpointer 为同一能力域。
""",
        encoding="utf-8",
    )


def rebuild_manifest() -> dict:
    collected_at = datetime.now(timezone.utc).isoformat()
    files: list[dict] = []
    for path in sorted(KB.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(KB).as_posix()
        if rel in {"MANIFEST.json", "README.md"}:
            continue
        parts = Path(rel).parts
        if len(parts) == 1:
            category = "(root)"
        elif parts[0] == "examples":
            category = "/".join(parts[:2])
        elif parts[0] == "faq" and len(parts) > 2 and parts[1] == "errors":
            category = "faq/errors"
        else:
            category = parts[0]

        source_url = None
        note = None
        if rel.endswith(".ipynb"):
            source_url = f"local://data/langgraph/examples/rag/{Path(rel).name}"
            note = "copied_from_local_archive"
        elif rel == "reference/api_index.md":
            source_url = "https://reference.langchain.com/python/langgraph/"
            note = "handwritten_index"
        elif rel.endswith("README.md") and rel.startswith("examples/"):
            note = "curated_readme"
        elif rel == "concepts/durable-execution.md":
            source_url = "https://docs.langchain.com/oss/python/langgraph/persistence"
            note = "redirect_stub_to_persistence"
        elif rel.endswith(".md"):
            # 默认认为来自 docs 渲染页或 GitHub mdx 镜像
            slug = Path(rel).stem
            if "errors/" in rel:
                source_url = (
                    f"{JSDELIVR}/src/oss/langgraph/errors/{slug}.mdx"
                )
            elif rel == "faq/common-errors.md":
                source_url = f"{JSDELIVR}/src/oss/common-errors.mdx"
            else:
                source_url = f"{JSDELIVR}/src/oss/langgraph/{slug}.mdx"

        files.append(
            {
                "relative_path": rel,
                "source_url": source_url,
                "category": category,
                "status": "ok",
                "bytes": path.stat().st_size,
                "error": None,
                **({"note": note} if note else {}),
            }
        )

    total_bytes = sum(f["bytes"] for f in files)
    return {
        "collected_at_utc": collected_at,
        "source_base": "https://docs.langchain.com/oss/python/langgraph",
        "mirror": JSDELIVR,
        "category_purpose": CATEGORY_PURPOSE,
        "totals": {
            "files_ok": len(files),
            "files_failed": 0,
            "bytes": total_bytes,
        },
        "failed": [],
        "files": files,
    }


def write_readme(manifest: dict) -> None:
    by_cat: dict[str, list[str]] = {}
    for e in manifest["files"]:
        by_cat.setdefault(e["category"], []).append(e["relative_path"])

    total_bytes = manifest["totals"]["bytes"]
    lines = [
        "# LangGraph Knowledge Base",
        "",
        "模拟研发部门已有的 LangGraph 技术知识资产。",
        "",
        "## Source",
        "",
        "- Docs base: `https://docs.langchain.com/oss/python/langgraph`",
        f"- GitHub mirror (jsDelivr): `{JSDELIVR}`",
        f"- Collected at (UTC): `{manifest['collected_at_utc']}`",
        "- Format: official Markdown / MDX 正文 + curated RAG notebooks",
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
            f"- Files OK: **{manifest['totals']['files_ok']}**",
            f"- Files failed: **{manifest['totals']['files_failed']}**",
            f"- Total size: **{total_bytes}** bytes"
            f" (~{total_bytes / 1024 / 1024:.2f} MiB)",
            "",
            "## Exclusions",
            "",
            "- 不包含 `libs` 源码、tests、CI、lock 文件",
            "- 不包含 JS changelog / frontend / LangSmith 平台营销页",
            "- 不把整个 `data/langgraph` monorepo 作为知识库",
            "- `concepts/durable-execution.md` 为官方合并后的索引入口（指向 persistence）",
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

    (KB / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for rel, repo_path in REPAIR_MAP.items():
        url = f"{JSDELIVR}/{repo_path}"
        dest = KB / rel
        print(f"GET {url}")
        data = fetch(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"  -> {rel} ({len(data)} bytes)")

    write_durable_execution_stub()
    print("Wrote concepts/durable-execution.md stub")

    manifest = rebuild_manifest()
    (KB / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_readme(manifest)
    print(
        f"OK files={manifest['totals']['files_ok']} "
        f"bytes={manifest['totals']['bytes']}"
    )


if __name__ == "__main__":
    main()
