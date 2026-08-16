"""Markdown 文档清洗：去除导航噪声，保留标题 / 代码块 / 表格。

本模块只做清洗，不做 chunk / embedding / 向量入库。
"""

from __future__ import annotations

import re

from langgraph_rag.retrieval.schema import CleanDocument, Document, DocumentMetadata

# 用于临时替换 fenced code，避免清洗规则误伤代码内容
_CODE_PLACEHOLDER = "<<<CODE_BLOCK_{index}>>>"

# 整行匹配即删除的导航 / 页脚噪声（大小写不敏感）
_NOISE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*Previous\s*$", re.IGNORECASE),
    re.compile(r"^\s*Next\s*$", re.IGNORECASE),
    re.compile(r"^\s*Edit this page\b.*$", re.IGNORECASE),
    re.compile(r"^\s*Table of contents\s*$", re.IGNORECASE),
    re.compile(r"^\s*Connect these docs\b.*$", re.IGNORECASE),
    re.compile(r"^\s*\[?Edit this page on GitHub\]?.*$", re.IGNORECASE),
    re.compile(r"^\s*\[?file an issue\]?.*$", re.IGNORECASE),
    re.compile(r"^\s*>\s*##\s*Documentation Index\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*>\s*Fetch the complete documentation index at:.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*>\s*Use this file to discover all available pages.*$",
        re.IGNORECASE,
    ),
)

# 单独成行的 MDX / HTML 壳（不含正文内容时删除）
_MDX_SHELL_LINE = re.compile(
    r"^\s*</?(?:Expandable|CodeGroup|Columns|Card|Tip|Callout|Icon|div"
    r"|Accordion|Tab|Tabs)(?:\s[^>]*)?/?>\s*$",
    re.IGNORECASE,
)

# 块级噪声：source-links / Callout 包裹的 Edit/Connect
_BLOCK_NOISE = re.compile(
    r"<div\s+className=\"source-links\">[\s\S]*?</div>",
    re.IGNORECASE,
)

_FENCE_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)", re.MULTILINE)


def extract_title(markdown: str) -> str:
    """从 Markdown 中提取首个一级或任意标题。"""
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return re.sub(r"^#+\s*", "", stripped).strip()
    # YAML frontmatter title
    fm = re.match(r"^---\s*\n([\s\S]*?)\n---", markdown)
    if fm:
        m = re.search(r"^title:\s*[\"']?(.+?)[\"']?\s*$", fm.group(1), re.MULTILINE)
        if m:
            return m.group(1).strip()
    return ""


def has_code_fence(markdown: str) -> bool:
    """是否包含 fenced 代码块。"""
    return bool(_FENCE_RE.search(markdown))


def clean_markdown(text: str) -> str:
    """清洗 Markdown 字符串，返回清洗后正文。"""
    if not text:
        return ""

    # 1) 保护代码块
    code_blocks: list[str] = []

    def _store_code(match: re.Match[str]) -> str:
        code_blocks.append(match.group(0))
        return _CODE_PLACEHOLDER.format(index=len(code_blocks) - 1)

    protected = _FENCE_RE.sub(_store_code, text)

    # 2) 删除块级噪声
    protected = _BLOCK_NOISE.sub("", protected)

    # 3) 按行过滤
    cleaned_lines: list[str] = []
    for raw_line in protected.splitlines():
        line = raw_line.rstrip()
        if any(p.match(line) for p in _NOISE_LINE_PATTERNS):
            continue
        if _MDX_SHELL_LINE.match(line):
            continue
        # 去掉仅含 *** / --- 分隔且前后无实质内容时可保留一条；此处保留表格分隔线
        cleaned_lines.append(line)

    # 4) 压缩连续空行
    normalized: list[str] = []
    blank_streak = 0
    for line in cleaned_lines:
        if line.strip() == "":
            blank_streak += 1
            if blank_streak <= 1:
                normalized.append("")
            continue
        blank_streak = 0
        # 行内多余空白：折叠连续空格（不破坏表格对齐过分；仅压 2+ 空格为单空格对非表格行）
        if "|" in line and line.strip().startswith("|"):
            normalized.append(line)
        else:
            normalized.append(re.sub(r"[ \t]{2,}", " ", line))

    result = "\n".join(normalized).strip() + ("\n" if normalized else "")

    # 5) 还原代码块
    for index, block in enumerate(code_blocks):
        result = result.replace(_CODE_PLACEHOLDER.format(index=index), block)

    return result


def clean_document(
    source: Document | str,
    *,
    doc_id: str | None = None,
    metadata: DocumentMetadata | None = None,
) -> CleanDocument:
    """清洗 Document 或 Markdown 字符串，返回 CleanDocument。"""
    if isinstance(source, Document):
        original = source.content
        meta = source.metadata
        oid = source.id
    else:
        original = source
        if metadata is None:
            raise ValueError("清洗纯字符串时必须提供 metadata")
        meta = metadata
        oid = doc_id or "anonymous"

    cleaned = clean_markdown(original)
    # 若清洗后标题缺失，用 metadata.title 兜底不改 content
    title = extract_title(cleaned) or meta.title
    new_meta = meta.model_copy(update={"title": title})

    return CleanDocument(
        id=oid,
        content=cleaned,
        metadata=new_meta,
        cleaned=True,
        original_chars=len(original),
    )
