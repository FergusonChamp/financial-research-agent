"""审计 data/knowledge_base/langgraph/，生成审计报告与资产管理 MANIFEST。

不爬取、不下载；仅扫描本地已有知识资产。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.retrieval.cleaner import extract_title, has_code_fence

KB_ROOT = ROOT / "data" / "knowledge_base" / "langgraph"
AUDIT_OUT = ROOT / "data" / "kb_audit_report.json"
MANIFEST_OUT = KB_ROOT / "MANIFEST.json"
COLLECT_ARCHIVE = KB_ROOT / "MANIFEST.collect.json"

CORPUS_SUFFIXES = {".md", ".mdx", ".ipynb"}
SKIP_NAMES = {"MANIFEST.json", "MANIFEST.collect.json"}


def document_id_from_path(rel: Path) -> str:
    """由相对路径生成稳定文档 id，如 langgraph_concepts_overview。"""
    parts = list(rel.with_suffix("").parts)
    slug = "_".join(parts).replace("-", "_")
    return f"langgraph_{slug}"


def category_from_path(rel: Path) -> str:
    """从相对路径推断 category。"""
    parts = rel.parts
    if not parts:
        return "unknown"
    if parts[0] == "examples" and len(parts) > 1:
        return f"examples/{parts[1]}"
    if parts[0] == "faq" and len(parts) > 1 and parts[1] == "errors":
        return "faq/errors"
    return parts[0]


def priority_for_category(category: str, rel: Path) -> str:
    """按类别与文件名分配 priority。"""
    name = rel.name.lower()
    if "changelog" in name or category == "reference":
        return "low"
    if category.startswith("faq"):
        return "medium"
    if category in {"concepts", "tutorials", "how_to"} or category.startswith(
        "examples"
    ):
        return "high"
    return "medium"


def approx_tokens(chars: int) -> int:
    """粗略 token 估算（chars/4），避免引入 tiktoken。"""
    return max(0, chars // 4)


def load_text(path: Path) -> str:
    """读取文本；notebook 取单元格 source 拼接。"""
    if path.suffix.lower() == ".ipynb":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return ""
        chunks: list[str] = []
        for cell in data.get("cells", []):
            src = cell.get("source", "")
            if isinstance(src, list):
                chunks.append("".join(src))
            elif isinstance(src, str):
                chunks.append(src)
        return "\n".join(chunks)
    return path.read_text(encoding="utf-8", errors="replace")


def recommend(rel: Path, text: str, chars: int) -> str:
    """给出 keep / skip / review 建议。"""
    name = rel.name.lower()
    if chars == 0:
        return "skip"
    if name == "readme.md":
        return "skip"
    if name == "durable-execution.md" and "已合并至" in text:
        return "skip"
    if name == "api_index.md" and chars < 2000:
        return "review"
    return "keep"


def description_for(rel: Path, title: str, category: str) -> str:
    """生成简短资产描述。"""
    if title:
        return f"{category} — {title}"
    return f"{category} — {rel.as_posix()}"


def archive_collect_manifest() -> None:
    """将旧采集版 MANIFEST 归档为 MANIFEST.collect.json。"""
    if not MANIFEST_OUT.exists():
        return
    try:
        data = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    # 新格式已有 documents 字段则不再归档覆盖
    if isinstance(data, dict) and "documents" in data:
        return
    if not COLLECT_ARCHIVE.exists():
        shutil.copy2(MANIFEST_OUT, COLLECT_ARCHIVE)
    else:
        # 已有归档时，仅当当前文件仍是采集格式才覆盖归档
        shutil.copy2(MANIFEST_OUT, COLLECT_ARCHIVE)


def iter_corpus_files() -> list[Path]:
    """列出知识库语料文件。"""
    files: list[Path] = []
    for path in sorted(KB_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.name in SKIP_NAMES:
            continue
        if path.suffix.lower() not in CORPUS_SUFFIXES:
            continue
        files.append(path)
    return files


def audit() -> dict:
    """执行审计并写报告 / MANIFEST。"""
    archive_collect_manifest()

    reports: list[dict] = []
    documents: list[dict] = []

    for path in iter_corpus_files():
        rel = path.relative_to(KB_ROOT)
        text = load_text(path)
        chars = len(text)
        size = path.stat().st_size
        category = category_from_path(rel)
        title = extract_title(text)
        if not title and path.suffix.lower() == ".ipynb":
            title = path.stem.replace("_", " ")
        recommendation = recommend(rel, text, chars)
        doc_id = document_id_from_path(rel)
        priority = priority_for_category(category, rel)
        enabled = recommendation == "keep"

        # 标题行：优先 markdown #；否则 frontmatter 已在 extract_title
        headings = [
            re.sub(r"^#+\s*", "", ln.strip())
            for ln in text.splitlines()
            if ln.strip().startswith("#")
        ][:10]

        reports.append(
            {
                "file": rel.as_posix(),
                "category": category,
                "size": size,
                "chars": chars,
                "approx_tokens": approx_tokens(chars),
                "has_code": has_code_fence(text)
                if path.suffix.lower() != ".ipynb"
                else ("```" in text or "code" in text.lower()[:500]),
                "is_empty": chars == 0,
                "title": title,
                "headings": headings,
                "summary": text[:200].replace("\n", " "),
                "recommendation": recommendation,
            }
        )

        documents.append(
            {
                "id": doc_id,
                "path": rel.as_posix(),
                "category": category,
                "title": title or path.stem,
                "enabled": enabled,
                "priority": priority,
                "description": description_for(rel, title, category),
            }
        )

    report_doc = {
        "kb_root": str(KB_ROOT.as_posix()),
        "document_count": len(reports),
        "documents": reports,
    }
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(
        json.dumps(report_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest_doc = {"documents": documents}
    MANIFEST_OUT.write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    keep = sum(1 for d in documents if d["enabled"])
    print(f"Audited {len(reports)} files -> {AUDIT_OUT}")
    print(f"MANIFEST {len(documents)} docs (enabled={keep}) -> {MANIFEST_OUT}")
    if COLLECT_ARCHIVE.exists():
        print(f"Collect archive -> {COLLECT_ARCHIVE}")
    return report_doc


if __name__ == "__main__":
    audit()
