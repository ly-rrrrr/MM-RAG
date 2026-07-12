import uuid
import os
from concurrent.futures import ThreadPoolExecutor
import asyncio
from sqlalchemy import select
from app.models.db import Document, DocumentChunk, KnowledgeBase, DocumentStatus
from app.db.session import AsyncSessionLocal
from app.db.vector_store import VectorStore
from app.services.embedding import EmbeddingService
from app.services.chunking import build_chunks
from app.services.indexing import sha256_file
from app.core.config import settings
from app.core.logger import logger
from langchain_text_splitters import RecursiveCharacterTextSplitter

_process_pool = None


def _get_process_pool():
    """获取线程池（CPU 核数 - 1 个 worker，最少 2 个）"""
    global _process_pool
    if _process_pool is None:
        workers = max(2, (os.cpu_count() or 4) - 1)
        _process_pool = ThreadPoolExecutor(max_workers=workers)
        logger.info(f"文档处理线程池已创建，workers={workers}")
    return _process_pool


# =============================================================================
# 线程池中执行的同步函数（所有 CPU/IO 密集型操作在这里）
# =============================================================================

def _is_markdown_content(text: str) -> bool:
    """
    通过内容嗅探判断文本是否包含 Markdown 标题结构。
    用于 file_type 未能正确标记时的兜底检测。
    """
    import re
    lines = text.strip().split("\n")
    head = lines[:30]  # 取前 30 行判断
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


def _chunk_markdown(text: str) -> list:
    """
    Markdown 文档专用分块策略。

    第一级：MarkdownHeaderTextSplitter — 按 # / ## / ### / #### 标题层级切分，
            保留标题层级元数据（h1/h2/h3/h4）。
    第二级：超大块（> CHUNK_SIZE）再用 RecursiveCharacterTextSplitter 二次切分，
            标题元数据继承给子块。

    返回 [(content: str, heading_meta: dict), ...]
    """
    from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

    # 一级：按标题层级切分
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
        ],
        strip_headers=False,  # 标题文本保留在 chunk 内容中
    )
    header_docs = header_splitter.split_text(text)

    # 二级：超大块二次切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=min(settings.CHUNK_OVERLAP, 50),
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )

    result = []
    for doc in header_docs:
        content = doc.page_content.strip()
        if not content:
            continue
        if len(content) <= settings.CHUNK_SIZE:
            result.append((content, dict(doc.metadata)))
        else:
            sub_splits = text_splitter.split_text(content)
            for sub in sub_splits:
                sub = sub.strip()
                if sub:
                    result.append((sub, dict(doc.metadata)))
    return result


def _clear_doc_index(session, doc):
    """删除指定文档的旧 chunk 记录和 Chroma 向量，作为全量重建兜底。"""
    old_chunks = session.execute(
        select(DocumentChunk).where(DocumentChunk.doc_id == doc.id)
    ).scalars().all()
    chroma_ids = [c.chroma_id for c in old_chunks if c.chunk_level != "parent" and c.chroma_id]
    if chroma_ids:
        VectorStore.delete_by_ids(doc.kb_id, chroma_ids)
    for chunk in old_chunks:
        session.delete(chunk)
    session.flush()


def _write_parent_child_index(session, doc, parent_chunks, child_chunks):
    """写入一组全新的 parent-child chunk；仅 child 进入向量库。"""
    import uuid as _uuid

    texts = [c.content for c in child_chunks]
    embeddings = EmbeddingService.embed_texts(texts)

    parent_id_map = {}
    for parent in parent_chunks:
        parent_row = DocumentChunk(
            doc_id=doc.id,
            kb_id=doc.kb_id,
            chroma_id=f"doc{doc.id}_parent{parent.chunk_index}_{_uuid.uuid4().hex[:8]}",
            content=parent.content,
            chunk_index=parent.chunk_index,
            page_num=parent.page_num,
            token_count=len(parent.content),
            parent_id=None,
            chunk_level="parent",
            chunk_hash=parent.chunk_hash,
            source_type=parent.source_type,
            pipeline_version=settings.PIPELINE_VERSION,
            embedding_model=settings.EMBEDDING_MODEL,
        )
        session.add(parent_row)
        session.flush()
        parent_id_map[parent.chunk_index] = parent_row.id

    chroma_ids = []
    chroma_metadatas = []
    for i, (chunk, embedding) in enumerate(zip(child_chunks, embeddings)):
        chroma_id = f"doc{doc.id}_child{i}_{_uuid.uuid4().hex[:8]}"
        parent_id = parent_id_map.get(chunk.parent_index)
        chroma_ids.append(chroma_id)
        metadata = {
            "doc_id": doc.id,
            "kb_id": doc.kb_id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "page_num": chunk.page_num or 0,
            "chunk_index": i,
            "source_type": chunk.source_type,
            "chunk_level": "child",
            "parent_id": parent_id or 0,
            "chunk_hash": chunk.chunk_hash,
            "tags": doc.tags or "",
        }
        metadata.update({k: v for k, v in chunk.metadata.items() if v})
        chroma_metadatas.append(metadata)
        session.add(DocumentChunk(
            doc_id=doc.id,
            kb_id=doc.kb_id,
            chroma_id=chroma_id,
            content=chunk.content,
            chunk_index=i,
            page_num=chunk.page_num,
            token_count=len(chunk.content),
            parent_id=parent_id,
            chunk_level="child",
            chunk_hash=chunk.chunk_hash,
            source_type=chunk.source_type,
            pipeline_version=settings.PIPELINE_VERSION,
            embedding_model=settings.EMBEDDING_MODEL,
        ))

    if chroma_ids:
        VectorStore.add_documents(
            kb_id=doc.kb_id,
            ids=chroma_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=chroma_metadatas,
        )
    return len(child_chunks)


def _write_incremental_parent_child_index(session, doc, parent_chunks, child_chunks):
    """parent-child 模式下的索引层增量热更新。"""
    import uuid as _uuid
    from collections import defaultdict, deque
    from app.services.incremental_index import plan_parent_hash_diff

    old_parents = session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.doc_id == doc.id)
        .where(DocumentChunk.chunk_level == "parent")
    ).scalars().all()

    if not old_parents:
        return _write_parent_child_index(session, doc, parent_chunks, child_chunks)

    plan = plan_parent_hash_diff(
        [p.chunk_hash for p in old_parents],
        [p.chunk_hash for p in parent_chunks],
    )
    if not plan.has_changes:
        child_count = len(session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.doc_id == doc.id)
            .where(DocumentChunk.chunk_level == "child")
        ).scalars().all())
        logger.info(f"[incremental] 文档 [{doc.id}] parent_hash 未变化，跳过向量更新")
        return child_count

    reusable_by_hash = defaultdict(deque)
    removed_by_hash = defaultdict(int)
    for chunk_hash in plan.removed_hashes:
        removed_by_hash[chunk_hash] += 1

    parents_to_remove = []
    for parent in old_parents:
        if removed_by_hash[parent.chunk_hash] > 0:
            parents_to_remove.append(parent)
            removed_by_hash[parent.chunk_hash] -= 1
        else:
            reusable_by_hash[parent.chunk_hash].append(parent)

    remove_parent_ids = [p.id for p in parents_to_remove]
    if remove_parent_ids:
        old_children = session.execute(
            select(DocumentChunk).where(DocumentChunk.parent_id.in_(remove_parent_ids))
        ).scalars().all()
        VectorStore.delete_by_ids(doc.kb_id, [c.chroma_id for c in old_children if c.chroma_id])
        for child in old_children:
            session.delete(child)
        for parent in parents_to_remove:
            session.delete(parent)
        session.flush()

    parent_id_map = {}
    added_parent_indexes = set()
    for parent in parent_chunks:
        reusable = reusable_by_hash[parent.chunk_hash]
        if reusable:
            parent_row = reusable.popleft()
            parent_row.chunk_index = parent.chunk_index
            parent_row.page_num = parent.page_num
            parent_row.source_type = parent.source_type
            parent_id_map[parent.chunk_index] = parent_row.id
            continue

        parent_row = DocumentChunk(
            doc_id=doc.id,
            kb_id=doc.kb_id,
            chroma_id=f"doc{doc.id}_parent{parent.chunk_index}_{_uuid.uuid4().hex[:8]}",
            content=parent.content,
            chunk_index=parent.chunk_index,
            page_num=parent.page_num,
            token_count=len(parent.content),
            parent_id=None,
            chunk_level="parent",
            chunk_hash=parent.chunk_hash,
            source_type=parent.source_type,
            pipeline_version=settings.PIPELINE_VERSION,
            embedding_model=settings.EMBEDDING_MODEL,
        )
        session.add(parent_row)
        session.flush()
        parent_id_map[parent.chunk_index] = parent_row.id
        added_parent_indexes.add(parent.chunk_index)

    new_children = [c for c in child_chunks if c.parent_index in added_parent_indexes]
    if new_children:
        texts = [c.content for c in new_children]
        embeddings = EmbeddingService.embed_texts(texts)
        chroma_ids = []
        chroma_metadatas = []
        for chunk, embedding in zip(new_children, embeddings):
            chroma_id = f"doc{doc.id}_child{chunk.chunk_index}_{_uuid.uuid4().hex[:8]}"
            parent_id = parent_id_map.get(chunk.parent_index)
            chroma_ids.append(chroma_id)
            metadata = {
                "doc_id": doc.id,
                "kb_id": doc.kb_id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "page_num": chunk.page_num or 0,
                "chunk_index": chunk.chunk_index,
                "source_type": chunk.source_type,
                "chunk_level": "child",
                "parent_id": parent_id or 0,
                "chunk_hash": chunk.chunk_hash,
                "tags": doc.tags or "",
            }
            metadata.update({k: v for k, v in chunk.metadata.items() if v})
            chroma_metadatas.append(metadata)
            session.add(DocumentChunk(
                doc_id=doc.id,
                kb_id=doc.kb_id,
                chroma_id=chroma_id,
                content=chunk.content,
                chunk_index=chunk.chunk_index,
                page_num=chunk.page_num,
                token_count=len(chunk.content),
                parent_id=parent_id,
                chunk_level="child",
                chunk_hash=chunk.chunk_hash,
                source_type=chunk.source_type,
                pipeline_version=settings.PIPELINE_VERSION,
                embedding_model=settings.EMBEDDING_MODEL,
            ))

        VectorStore.add_documents(
            kb_id=doc.kb_id,
            ids=chroma_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=chroma_metadatas,
        )

    child_count = len(session.execute(
        select(DocumentChunk)
        .where(DocumentChunk.doc_id == doc.id)
        .where(DocumentChunk.chunk_level == "child")
    ).scalars().all())
    logger.info(
        f"[incremental] 文档 [{doc.id}] 热更新完成，reuse={len(plan.reused_hashes)} "
        f"remove={len(plan.removed_hashes)} add={len(plan.added_hashes)}"
    )
    return child_count


def _sync_process_doc(doc_id: int, incremental: bool = False):
    """
    同步函数，运行在线程池中，执行文档解析 → 分块 → 向量化 → ChromaDB 写入。
    完成后返回 (True, chunk_count) 或 (False, error_msg)。
    """
    from sqlalchemy.orm import Session
    from app.db.session import sync_engine
    from app.models.db import Document, DocumentChunk, KnowledgeBase, DocumentStatus
    from app.parsers import get_parser
    from app.services.embedding import EmbeddingService
    from app.db.vector_store import VectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    import uuid as _uuid

    session = Session(sync_engine)
    try:
        doc = session.execute(
            select(Document).where(Document.id == doc_id)
        ).scalar_one_or_none()

        if not doc:
            return False, "文档不存在"

        logger.info(f"[线程池] 开始处理文档 [{doc_id}]: {doc.filename}")

        # 1. 解析文档
        parser = get_parser(doc.file_type)
        parsed = parser.parse(doc.file_path)

        if not parsed.pages:
            return False, "文档解析结果为空"

        # 2. 分块 — 按文档类型路由（Markdown → 标题层级切分，其他 → block-aware 切分）
        parent_chunks, child_chunks = build_chunks(parsed, doc.file_type, settings)
        if not child_chunks:
            return False, "文档分块结果为空"

        logger.info(
            f"[线程池] 文档 [{doc_id}] 分块完成，parent={len(parent_chunks)} child={len(child_chunks)} "
            f"strategy={settings.CHUNK_STRATEGY}"
        )

        if incremental and settings.CHUNK_STRATEGY == "parent_child":
            chunk_count = _write_incremental_parent_child_index(session, doc, parent_chunks, child_chunks)
            doc.file_hash = doc.file_hash or sha256_file(doc.file_path)
            doc.parser_version = "parser-v1"
            doc.chunk_strategy = settings.CHUNK_STRATEGY
            doc.pipeline_version = settings.PIPELINE_VERSION
            doc.status = DocumentStatus.completed
            doc.chunk_count = chunk_count
            session.commit()
            logger.info(f"[incremental] 文档 [{doc_id}] 增量处理完成，chunk_count={chunk_count}")
            return True, chunk_count

        if incremental:
            _clear_doc_index(session, doc)

        # 3. 向量化：只对子 chunk 计算 embedding，parent chunk 仅作为生成上下文存储
        texts = [c.content for c in child_chunks]
        embeddings = EmbeddingService.embed_texts(texts)

        # 4. 先写 parent chunks，flush 后 child 才能引用 parent_id
        parent_id_map = {}
        for parent in parent_chunks:
            parent_chroma_id = f"doc{doc_id}_parent{parent.chunk_index}_{_uuid.uuid4().hex[:8]}"
            parent_row = DocumentChunk(
                doc_id=doc_id,
                kb_id=doc.kb_id,
                chroma_id=parent_chroma_id,
                content=parent.content,
                chunk_index=parent.chunk_index,
                page_num=parent.page_num,
                token_count=len(parent.content),
                parent_id=None,
                chunk_level="parent",
                chunk_hash=parent.chunk_hash,
                source_type=parent.source_type,
                pipeline_version=settings.PIPELINE_VERSION,
                embedding_model=settings.EMBEDDING_MODEL,
            )
            session.add(parent_row)
            session.flush()
            parent_id_map[parent.chunk_index] = parent_row.id

        # 5. 构建 ChromaDB 数据，只有 child chunks 进入向量库
        chroma_ids = []
        chroma_metadatas = []
        db_chunks = []

        for i, (chunk, embedding) in enumerate(zip(child_chunks, embeddings)):
            chroma_id = f"doc{doc_id}_child{i}_{_uuid.uuid4().hex[:8]}"
            parent_id = parent_id_map.get(chunk.parent_index)
            chroma_ids.append(chroma_id)
            metadata = {
                "doc_id": doc_id,
                "kb_id": doc.kb_id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "page_num": chunk.page_num or 0,
                "chunk_index": i,
                "source_type": chunk.source_type,
                "chunk_level": "child",
                "parent_id": parent_id or 0,
                "chunk_hash": chunk.chunk_hash,
                "tags": doc.tags or "",
            }
            metadata.update({k: v for k, v in chunk.metadata.items() if v})
            chroma_metadatas.append(metadata)
            db_chunks.append(DocumentChunk(
                doc_id=doc_id,
                kb_id=doc.kb_id,
                chroma_id=chroma_id,
                content=chunk.content,
                chunk_index=i,
                page_num=chunk.page_num,
                token_count=len(chunk.content),
                parent_id=parent_id,
                chunk_level="child",
                chunk_hash=chunk.chunk_hash,
                source_type=chunk.source_type,
                pipeline_version=settings.PIPELINE_VERSION,
                embedding_model=settings.EMBEDDING_MODEL,
            ))

        # 6. 写入 ChromaDB
        VectorStore.add_documents(
            kb_id=doc.kb_id,
            ids=chroma_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=chroma_metadatas,
        )

        # 7. 写入 MySQL child chunks
        for chunk in db_chunks:
            session.add(chunk)

        doc.file_hash = doc.file_hash or sha256_file(doc.file_path)
        doc.parser_version = "parser-v1"
        doc.chunk_strategy = settings.CHUNK_STRATEGY
        doc.pipeline_version = settings.PIPELINE_VERSION
        doc.status = DocumentStatus.completed
        doc.chunk_count = len(child_chunks)

        # 更新知识库文档数
        kb = session.execute(
            select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id)
        ).scalar_one_or_none()
        if kb and not incremental:
            kb.doc_count = (kb.doc_count or 0) + 1

        session.commit()
        logger.info(f"[线程池] 文档 [{doc_id}] 处理完成，{len(child_chunks)} 个子向量已入库")
        return True, len(child_chunks)

    except Exception as e:
        session.rollback()
        err_msg = str(e)
        if "未识别到文字内容" in err_msg or "图片文件无效" in err_msg or "图片中未识别到文字" in err_msg:
            err_msg = "图片中未识别到文字内容，无法入库，请上传包含文字的图片"
        logger.error(f"[线程池] 文档 [{doc_id}] 处理失败: {err_msg}")

        doc = session.execute(
            select(Document).where(Document.id == doc_id)
        ).scalar_one_or_none()
        if doc:
            doc.status = DocumentStatus.failed
            doc.error_msg = err_msg[:500]
            session.commit()

        return False, err_msg

    finally:
        session.close()


def _sync_process_audio_doc(doc_id: int, asr_text: str):
    """处理 ASR 识别文本（分块+向量化），运行在线程池中"""
    from sqlalchemy.orm import Session
    from app.db.session import sync_engine
    from app.models.db import Document, KnowledgeBase, DocumentStatus, DocumentChunk
    from app.services.embedding import EmbeddingService
    from app.db.vector_store import VectorStore
    from app.parsers.voice import VoiceParser
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    import uuid as _uuid

    session = Session(sync_engine)
    try:
        doc = session.execute(
            select(Document).where(Document.id == doc_id)
        ).scalar_one_or_none()
        if not doc:
            return

        parsed = VoiceParser(asr_text=asr_text).parse(doc.file_path)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )

        all_chunks = []
        for page in parsed.pages:
            if not page.content.strip():
                continue
            splits = splitter.split_text(page.content)
            for split in splits:
                if split.strip():
                    all_chunks.append((split.strip(), page.page_num or 0, "text"))

        if not all_chunks:
            raise ValueError("文档分块结果为空")

        texts = [c[0] for c in all_chunks]
        embeddings = EmbeddingService.embed_texts(texts)

        chroma_ids = []
        chroma_metadatas = []
        for i, ((content, page_num, source_type), embedding) in enumerate(zip(all_chunks, embeddings)):
            chroma_id = f"doc{doc_id}_chunk{i}_{_uuid.uuid4().hex[:8]}"
            chroma_ids.append(chroma_id)
            chroma_metadatas.append({
                "doc_id": doc_id,
                "kb_id": doc.kb_id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "page_num": page_num,
                "chunk_index": i,
                "source_type": source_type,
                "tags": doc.tags or "",
            })

        VectorStore.add_documents(
            kb_id=doc.kb_id,
            ids=chroma_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=chroma_metadatas,
        )

        for i, (content, page_num, _) in enumerate(all_chunks):
            session.add(DocumentChunk(
                doc_id=doc_id,
                kb_id=doc.kb_id,
                chroma_id=chroma_ids[i],
                content=content,
                chunk_index=i,
                page_num=page_num,
                token_count=len(content),
            ))

        doc.status = DocumentStatus.completed
        doc.chunk_count = len(all_chunks)
        kb = session.execute(
            select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id)
        ).scalar_one_or_none()
        if kb:
            kb.doc_count = (kb.doc_count or 0) + 1

        session.commit()
        logger.info(f"[线程池] 语音文档 [{doc_id}] 处理完成，{len(all_chunks)} 个向量已入库")

    except Exception as e:
        session.rollback()
        logger.error(f"[线程池] 语音文档 [{doc_id}] 处理失败: {e}")
        doc = session.execute(
            select(Document).where(Document.id == doc_id)
        ).scalar_one_or_none()
        if doc:
            doc.status = DocumentStatus.failed
            doc.error_msg = str(e)[:500]
            session.commit()
    finally:
        session.close()


# =============================================================================
# 语音识别（线程池执行，支撑 async 语音服务）
# =============================================================================

def _run_async_in_thread(coro):
    """在当前线程中运行协程（用于 ThreadPoolExecutor 中调用 async 函数）"""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 已有事件循环，直接运行
            future = asyncio.ensure_future(coro)
            return loop.run_until_complete(future)
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        # 没有事件循环，创建新的
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _sync_voice_asr(doc_id: int, provider: str, api_key: str, api_secret: str, extra: dict) -> str:
    """在线程池中执行同步 ASR（内部通过新事件循环调用 async voice service）"""
    from app.services.voice_asr import VoiceASRService
    from sqlalchemy.orm import Session
    from app.db.session import sync_engine
    from app.models.db import Document
    from sqlalchemy import select

    # 从 DB 读取文件路径
    session = Session(sync_engine)
    try:
        doc = session.execute(select(Document).where(Document.id == doc_id)).scalar_one_or_none()
        file_path = doc.file_path if doc else ""
    finally:
        session.close()

    if not file_path:
        raise RuntimeError(f"文档 {doc_id} 文件路径不存在")

    # 构造协程，在新线程的事件循环中运行
    async def _do():
        return await VoiceASRService.recognize(
            file_path=file_path,
            provider=provider,
            api_key=api_key,
            api_secret=api_secret,
            extra_params=extra,
        )

    return _run_async_in_thread(_do())


# =============================================================================
# ASGI 事件循环中调用的 async 入口
# =============================================================================

async def _do_voice_asr(doc_id: int, provider: str, api_key: str, api_secret: str, extra: dict) -> str:
    """在事件循环中调用，在线程池执行同步 ASR"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        ThreadPoolExecutor(max_workers=1),
        _sync_voice_asr,
        doc_id, provider, api_key, api_secret, extra
    )


# =============================================================================
# 文档处理服务（async 入口，供路由层调用）
# =============================================================================

class DocumentService:

    @staticmethod
    async def _get_voice_config(doc_id: int) -> dict:
        """查询已启用的语音配置"""
        from app.models.db import VoiceConfig
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(VoiceConfig)
                .where(VoiceConfig.is_enabled == True)
                .order_by(VoiceConfig.is_default.desc())
                .limit(1)
            )
            cfg = result.scalar_one_or_none()
        return cfg

    @staticmethod
    async def process_document(doc_id: int, incremental: bool = False):
        """
        文档处理入口（async，供 asyncio.create_task 调用）。
        流程：查询文档信息 → 路由到线程池执行 CPU 密集型任务。
        事件循环始终保持空闲，不阻塞其他请求。
        """
        loop = asyncio.get_running_loop()
        pool = _get_process_pool()

        # 查询文档基本信息
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Document).where(Document.id == doc_id))
            doc = result.scalar_one_or_none()
            if not doc:
                return
            kb_id = doc.kb_id
            file_type = doc.file_type
            file_path = doc.file_path

        AUDIO_TYPES = {"mp3", "wav", "m4a", "aac", "ogg", "wma", "flac", "pcm"}

        if file_type.lower() in AUDIO_TYPES:
            # 语音文件：先 ASR，再进线程池处理
            cfg = await DocumentService._get_voice_config(doc_id)
            if not cfg:
                await _mark_failed_async(doc_id, "未找到已启用的语音识别配置，请前往「语音配置」页面添加并启用")
                return

            import json as _json
            extra = _json.loads(cfg.extra_params) if cfg.extra_params else {}

            # 验证配置完整性
            missing = []
            if not cfg.api_key: missing.append("API Key")
            if not cfg.api_secret: missing.append("Secret Key")
            if cfg.provider == "baidu" and not extra.get("app_id"): missing.append("App ID")
            if cfg.provider == "aliyun" and not extra.get("app_key"): missing.append("AppKey")
            if missing:
                await _mark_failed_async(doc_id, f"{cfg.provider} ASR 配置不完整，缺少: {', '.join(missing)}")
                return

            try:
                logger.info(f"[voice] 开始 ASR 识别文档 [{doc_id}]，provider={cfg.provider}")
                asr_text = await _do_voice_asr(doc_id, cfg.provider, cfg.api_key, cfg.api_secret, extra)
                logger.info(f"[voice] ASR 识别完成，文档 [{doc_id}]，结果长度={len(asr_text)}")
            except Exception as e:
                await _mark_failed_async(doc_id, f"语音识别失败: {e}")
                return

            # ASR 文本进线程池处理（分块+向量化）
            try:
                await loop.run_in_executor(pool, _sync_process_audio_doc, doc_id, asr_text)
                VectorStore._client = None
                VectorStore.get_client()
                await _invalidate_bm25_cache(kb_id)
            except Exception as e:
                await _mark_failed_async(doc_id, str(e))
        else:
            try:
                await loop.run_in_executor(pool, _sync_process_doc, doc_id, incremental)
                VectorStore._client = None
                VectorStore.get_client()
                await _invalidate_bm25_cache(kb_id)
            except Exception as e:
                await _mark_failed_async(doc_id, str(e))


async def _invalidate_bm25_cache(kb_id: int):
    """文档入库后失效 BM25 缓存"""
    try:
        from app.core.redis_client import cache_delete
        await cache_delete(f"kb:{kb_id}:bm25")
        logger.debug(f"BM25 缓存已失效: kb_id={kb_id}")
    except Exception:
        pass


async def _mark_failed_async(doc_id: int, err_msg: str):
    """异步方式将文档状态标记为失败"""
    if "未识别到文字内容" in err_msg or "图片文件无效" in err_msg or "图片中未识别到文字" in err_msg:
        err_msg = "图片中未识别到文字内容，无法入库，请上传包含文字的图片"
    try:
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Document).where(Document.id == doc_id))
            doc = result.scalar_one_or_none()
            if doc:
                doc.status = DocumentStatus.failed
                doc.error_msg = err_msg[:500]
                await db.commit()
    except Exception:
        pass
