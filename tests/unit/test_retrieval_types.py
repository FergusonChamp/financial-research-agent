"""检索数据类型测试。"""

from __future__ import annotations

from agent_base.retrieval import Chunk, Document, DocumentHit, Embedding, Metadata


def test_document_chunk_embedding_and_hit() -> None:
    meta = Metadata(source="doc.pdf", tenant_id="t1", tags=["a"])
    doc = Document(id="d1", content="全文", metadata=meta)
    chunk = Chunk(id="c1", document_id=doc.id, content="片段", metadata=meta, index=0)
    emb = Embedding(vector=[0.1, 0.2, 0.3], model="m")
    assert emb.dimensions == 3
    hit = DocumentHit.from_chunk(chunk, score=0.9)
    assert hit.id == "c1"
    assert hit.score == 0.9
    assert hit.metadata["document_id"] == "d1"
    assert hit.metadata["source"] == "doc.pdf"
