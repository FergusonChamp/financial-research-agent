"""读取知识库 Markdown，清洗后写入 data/processed_documents/。

仅处理 MANIFEST 中 enabled=true 的 markdown；不做 embedding / 向量入库。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.retrieval.cleaner import clean_document
from langgraph_rag.retrieval.schema import Document, DocumentMetadata

KB_ROOT = ROOT / "data" / "knowledge_base" / "langgraph"
MANIFEST_PATH = KB_ROOT / "MANIFEST.json"
OUT_DIR = ROOT / "data" / "processed_documents"

MARKDOWN_SUFFIXES = {".md", ".mdx"}


def load_manifest() -> list[dict]:
    """加载资产管理 MANIFEST。"""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {MANIFEST_PATH}，请先运行 scripts/audit_knowledge_base.py"
        )
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    docs = data.get("documents")
    if not isinstance(docs, list):
        raise ValueError("MANIFEST.json 缺少 documents 列表")
    return docs


def process() -> int:
    """清洗并落盘，返回成功条数。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = 0

    for entry in load_manifest():
        if not entry.get("enabled", False):
            continue
        rel = entry.get("path", "")
        path = KB_ROOT / rel
        if path.suffix.lower() not in MARKDOWN_SUFFIXES:
            continue
        if not path.is_file():
            print(f"SKIP missing: {rel}")
            continue

        content = path.read_text(encoding="utf-8", errors="replace")
        doc_id = entry["id"]
        meta = DocumentMetadata(
            source=rel,
            title=entry.get("title") or path.stem,
            category=entry.get("category") or "unknown",
            relative_path=rel,
            priority=entry.get("priority"),
            extra={"description": entry.get("description", "")},
        )
        raw = Document(id=doc_id, content=content, metadata=meta)
        cleaned = clean_document(raw)

        out_path = OUT_DIR / f"{doc_id}.json"
        payload = cleaned.model_dump(mode="json")
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written += 1
        print(f"OK {doc_id} -> {out_path.name}")

    print(f"Processed {written} documents -> {OUT_DIR}")
    return written


if __name__ == "__main__":
    process()
