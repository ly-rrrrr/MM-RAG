import re
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.indexing import pipeline_signature, sha256_text


@dataclass
class ChunkRecord:
    """统一分块记录。

    parent-child 模式下：parent 存 MySQL，child 入向量库。
    recursive 模式下：只返回 child，兼容旧逻辑。
    """

    content: str
    page_num: Optional[int]
    source_type: str
    chunk_index: int
    chunk_level: str = "child"
    parent_index: Optional[int] = None
    chunk_hash: str = ""
    metadata: dict = field(default_factory=dict)


def build_chunks(parsed, file_type: str, settings) -> Tuple[List[ChunkRecord], List[ChunkRecord]]:
    """根据配置构建 parent/child chunks。"""
    signature = pipeline_signature(settings)
    is_md = file_type.lower() == "md" or _is_markdown_content(parsed.full_text)
    if settings.CHUNK_STRATEGY == "parent_child":
        return _build_parent_child_chunks(parsed, settings, signature, is_md)
    return [], _build_recursive_chunks(parsed, settings, signature, is_md)


def _is_markdown_content(text: str) -> bool:
    lines = text.strip().split("\n")
    head = lines[:30]
    heading_count = sum(1 for line in head if re.match(r"^#{1,4}\s", line))
    if heading_count >= 2:
        return True
    if heading_count == 1:
        list_count = sum(
            1 for line in head
            if re.match(r"^\s*[-*+]\s", line) or re.match(r"^\s*\d+[\.\)]\s", line)
        )
        return list_count >= 2
    return False


def _child_splitter(settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=getattr(settings, "CHILD_CHUNK_SIZE", settings.CHUNK_SIZE),
        chunk_overlap=getattr(settings, "CHILD_CHUNK_OVERLAP", settings.CHUNK_OVERLAP),
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )


def _parent_splitter(settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=getattr(settings, "PARENT_CHUNK_SIZE", 1500),
        chunk_overlap=getattr(settings, "PARENT_CHUNK_OVERLAP", 150),
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )


def _legacy_splitter(settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )


def _markdown_units(text: str) -> List[tuple[str, dict]]:
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
        ],
        strip_headers=False,
    )
    docs = header_splitter.split_text(text)
    return [(doc.page_content.strip(), dict(doc.metadata)) for doc in docs if doc.page_content.strip()]


def _page_units(parsed) -> List[tuple[str, Optional[int], str, dict]]:
    units = []
    for page in parsed.pages:
        if page.blocks:
            for block in page.blocks:
                content = block.content.strip()
                if content:
                    units.append((content, page.page_num, block.type, {}))
        elif page.content.strip():
            units.append((page.content.strip(), page.page_num, "text", {}))
    return units


def _build_recursive_chunks(parsed, settings, signature: str, is_md: bool) -> List[ChunkRecord]:
    splitter = _legacy_splitter(settings)
    chunks: List[ChunkRecord] = []

    if is_md:
        for content, metadata in _markdown_units(parsed.full_text):
            splits = [content] if len(content) <= settings.CHUNK_SIZE else splitter.split_text(content)
            for split in splits:
                split = split.strip()
                if not split:
                    continue
                _append_chunk(chunks, split, 1, "markdown", "child", None, signature, metadata)
        return chunks

    for content, page_num, source_type, metadata in _page_units(parsed):
        if source_type in ("table", "image_text", "image_caption"):
            _append_chunk(chunks, content, page_num, source_type, "child", None, signature, metadata)
            continue
        for split in splitter.split_text(content):
            split = split.strip()
            if split:
                _append_chunk(chunks, split, page_num, "text", "child", None, signature, metadata)
    return chunks


def _build_parent_child_chunks(parsed, settings, signature: str, is_md: bool) -> Tuple[List[ChunkRecord], List[ChunkRecord]]:
    parent_splitter = _parent_splitter(settings)
    child_splitter = _child_splitter(settings)
    parents: List[ChunkRecord] = []
    children: List[ChunkRecord] = []

    if is_md:
        units = [(content, 1, "markdown", metadata) for content, metadata in _markdown_units(parsed.full_text)]
    else:
        units = _page_units(parsed)

    for content, page_num, source_type, metadata in units:
        parent_parts = [content] if len(content) <= settings.PARENT_CHUNK_SIZE else parent_splitter.split_text(content)
        for parent_text in parent_parts:
            parent_text = parent_text.strip()
            if not parent_text:
                continue
            parent_index = len(parents)
            parent_hash = sha256_text(parent_text + signature)
            parents.append(ChunkRecord(
                content=parent_text,
                page_num=page_num,
                source_type=source_type,
                chunk_index=parent_index,
                chunk_level="parent",
                parent_index=None,
                chunk_hash=parent_hash,
                metadata=dict(metadata),
            ))

            child_parts = [parent_text] if source_type in ("table", "image_text", "image_caption") else child_splitter.split_text(parent_text)
            for child_text in child_parts:
                child_text = child_text.strip()
                if not child_text:
                    continue
                _append_chunk(children, child_text, page_num, source_type, "child", parent_index, signature, metadata, parent_hash)

    return parents, children


def _append_chunk(
    chunks: List[ChunkRecord],
    content: str,
    page_num: Optional[int],
    source_type: str,
    chunk_level: str,
    parent_index: Optional[int],
    signature: str,
    metadata: dict,
    parent_hash: str = "",
):
    chunk_hash = sha256_text(content + parent_hash + signature)
    chunks.append(ChunkRecord(
        content=content,
        page_num=page_num,
        source_type=source_type,
        chunk_index=len(chunks),
        chunk_level=chunk_level,
        parent_index=parent_index,
        chunk_hash=chunk_hash,
        metadata=dict(metadata or {}),
    ))
