"""文档清洗单元测试。"""

from __future__ import annotations

from langgraph_rag.retrieval.cleaner import clean_document, clean_markdown
from langgraph_rag.retrieval.schema import Document, DocumentMetadata


def test_removes_navigation_noise() -> None:
    """应删除 Previous / Next / Edit this page 等导航噪声。"""
    raw = """# Title

Useful content here.

Previous
Next
Edit this page on GitHub
Table of contents
Connect these docs to Claude

## Section

More content.
"""
    cleaned = clean_markdown(raw)
    assert "Previous" not in cleaned
    assert "Next" not in cleaned
    assert "Edit this page" not in cleaned
    assert "Table of contents" not in cleaned
    assert "Connect these docs" not in cleaned
    assert "Useful content here." in cleaned
    assert "## Section" in cleaned


def test_keeps_code_blocks() -> None:
    """应保留 fenced 代码块内容。"""
    raw = """# Example

Previous

```python
def hello():
    print("Previous")  # 代码内的 Previous 必须保留
    return 1
```

Next
"""
    cleaned = clean_markdown(raw)
    assert "def hello():" in cleaned
    assert 'print("Previous")' in cleaned
    assert "```python" in cleaned
    # 导航行已删除
    lines = [ln.strip() for ln in cleaned.splitlines()]
    assert "Previous" not in lines
    assert "Next" not in lines


def test_metadata_preserved_on_clean_document() -> None:
    """CleanDocument 应保留并校正 metadata。"""
    meta = DocumentMetadata(
        source="concepts/overview.md",
        title="placeholder",
        category="concepts",
        relative_path="concepts/overview.md",
        priority="high",
    )
    doc = Document(
        id="langgraph_concepts_overview",
        content="# LangGraph overview\n\nBody.\n\nEdit this page\n",
        metadata=meta,
    )
    cleaned = clean_document(doc)
    assert cleaned.id == "langgraph_concepts_overview"
    assert cleaned.metadata.source == "concepts/overview.md"
    assert cleaned.metadata.category == "concepts"
    assert cleaned.metadata.title == "LangGraph overview"
    assert cleaned.cleaned is True
    assert cleaned.original_chars == len(doc.content)
    assert "Edit this page" not in cleaned.content
    assert "Body." in cleaned.content


def test_removes_documentation_index_banner() -> None:
    """应删除 Documentation Index 引导块。"""
    raw = """> ## Documentation Index
> Fetch the complete documentation index at: https://docs.langchain.com/llms.txt
> Use this file to discover all available pages before exploring further.

# Real Title

Content.
"""
    cleaned = clean_markdown(raw)
    assert "Documentation Index" not in cleaned
    assert "llms.txt" not in cleaned
    assert "# Real Title" in cleaned
    assert "Content." in cleaned
