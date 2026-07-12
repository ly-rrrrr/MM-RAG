import os
import uuid
import hashlib
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
import asyncio
from app.db.session import get_db
from app.models.db import User, KnowledgeBase, Document, DocumentStatus
from app.models.schemas import DocumentOut, Resp, PageResp
from app.api.deps import get_current_user, get_current_user_optional, require_permission
from app.core.config import settings
from app.core.logger import logger
from app.services.document import DocumentService
from typing import Optional

router = APIRouter(prefix="/docs", tags=["文档管理"])

ALLOWED_TYPES = {"pdf", "docx", "xlsx", "xls", "txt", "md", "csv"}
ALLOWED_IMAGE_TYPES = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
ALLOWED_AUDIO_TYPES = {"mp3", "wav", "m4a", "aac", "ogg", "wma", "flac", "pcm"}


@router.post("/upload", response_model=Resp)
async def upload_document(
    kb_id: int = Form(..., description="知识库ID"),
    tags: Optional[str] = Form(None, description="文档标签，逗号分隔"),
    file: UploadFile = File(..., description="文档文件"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    # 验证知识库权限：所有者、或公开、或角色授权
    kb_result = await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    kb = kb_result.scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    if kb.owner_id != current_user.id and not current_user.is_admin:
        from app.api.deps import get_user_kb_ids
        user_kb_ids = await get_user_kb_ids(db, current_user)
        if kb.id not in user_kb_ids:
            raise HTTPException(status_code=403, detail="无权向该知识库上传文档")

    # 同知识库内不允许重复文件名
    # 校验文件类型
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    is_image = ext in ALLOWED_IMAGE_TYPES
    is_audio = ext in ALLOWED_AUDIO_TYPES
    allowed = ALLOWED_IMAGE_TYPES if is_image else ALLOWED_TYPES
    if is_audio:
        allowed = ALLOWED_AUDIO_TYPES
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {ext}")

    # 读取文件内容
    content = await file.read()
    content_size = len(content)
    file_hash = hashlib.sha256(content).hexdigest()

    # 增量索引基础能力：同一知识库内相同内容不重复解析、切块和向量化。
    same_hash_result = await db.execute(
        select(Document).where(
            Document.kb_id == kb_id,
            Document.file_hash == file_hash,
            Document.status.in_([DocumentStatus.processing, DocumentStatus.completed]),
        )
    )
    same_hash_doc = same_hash_result.scalar_one_or_none()
    if same_hash_doc:
        return Resp(data=DocumentOut.model_validate(same_hash_doc), message="相同内容已存在，已跳过重复入库")

    # 同名但内容不同仍然拒绝，避免当前版本在无更新事务时误覆盖索引。
    existing = await db.execute(
        select(Document).where(Document.kb_id == kb_id, Document.filename == file.filename)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail=f"知识库内已存在同名文件「{file.filename}」")

    # 校验文件大小（图片/语音使用各自的限制）
    if is_audio:
        if content_size > settings.MAX_AUDIO_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"音频文件超过 {settings.MAX_AUDIO_SIZE_MB}MB 限制")
    elif is_image:
        if content_size > settings.MAX_IMAGE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"图片超过 {settings.MAX_IMAGE_SIZE_MB}MB 限制")
    else:
        if content_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"文件超过 {settings.MAX_FILE_SIZE_MB}MB 限制")

    # 保存原始文件
    save_dir = os.path.join(settings.UPLOAD_DIR, str(kb_id))
    os.makedirs(save_dir, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = os.path.join(save_dir, unique_name)
    with open(file_path, "wb") as f:
        f.write(content)

    # 创建文档记录，状态直接设为 processing，立即返回给前端
    doc = Document(
        kb_id=kb_id,
        filename=file.filename,
        file_path=file_path,
        file_type=ext,
        file_size=len(content),
        tags=tags,
        file_hash=file_hash,
        parser_version="parser-v1",
        chunk_strategy=settings.CHUNK_STRATEGY,
        pipeline_version=settings.PIPELINE_VERSION,
        status=DocumentStatus.processing,
    )
    db.add(doc)
    await db.flush()
    await db.refresh(doc)
    await db.commit()

    # 真正的后台异步处理：解析 + 向量化 + 入库（不阻塞请求）
    asyncio.create_task(DocumentService.process_document(doc.id))

    return Resp(data=DocumentOut.model_validate(doc), message="文件上传成功，正在后台处理")


@router.put("/{doc_id}/file", response_model=Resp)
async def update_document_file(
    doc_id: int,
    tags: Optional[str] = Form(None, description="文档标签，逗号分隔"),
    file: UploadFile = File(..., description="更新后的文档文件"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    """替换已有文档文件，并触发增量索引热更新。"""
    doc = await _get_doc_or_404(doc_id, db)

    kb_result = await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id))
    kb = kb_result.scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    if kb.owner_id != current_user.id and not current_user.is_admin:
        from app.api.deps import get_user_kb_ids
        user_kb_ids = await get_user_kb_ids(db, current_user)
        if kb.id not in user_kb_ids:
            raise HTTPException(status_code=403, detail="无权更新该文档")

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext != doc.file_type:
        raise HTTPException(status_code=400, detail=f"更新文件类型必须保持为 {doc.file_type}")
    if ext in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=400, detail="音频文档暂不支持增量更新，请删除后重新上传")
    if ext not in ALLOWED_TYPES and ext not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {ext}")

    content = await file.read()
    content_size = len(content)
    file_hash = hashlib.sha256(content).hexdigest()
    if file_hash == doc.file_hash and doc.status == DocumentStatus.completed:
        return Resp(data=DocumentOut.model_validate(doc), message="文档内容未变化，已跳过更新")

    same_hash_result = await db.execute(
        select(Document).where(
            Document.kb_id == doc.kb_id,
            Document.file_hash == file_hash,
            Document.id != doc.id,
            Document.status.in_([DocumentStatus.processing, DocumentStatus.completed]),
        )
    )
    if same_hash_result.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="知识库内已存在相同内容的其他文档")

    name_result = await db.execute(
        select(Document).where(
            Document.kb_id == doc.kb_id,
            Document.filename == file.filename,
            Document.id != doc.id,
        )
    )
    if name_result.scalar_one_or_none():
        raise HTTPException(status_code=409, detail=f"知识库内已存在同名文件「{file.filename}」")

    is_image = ext in ALLOWED_IMAGE_TYPES
    if is_image:
        if content_size > settings.MAX_IMAGE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"图片超过 {settings.MAX_IMAGE_SIZE_MB}MB 限制")
    else:
        if content_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"文件超过 {settings.MAX_FILE_SIZE_MB}MB 限制")

    save_dir = os.path.join(settings.UPLOAD_DIR, str(doc.kb_id))
    os.makedirs(save_dir, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = os.path.join(save_dir, unique_name)
    with open(file_path, "wb") as f:
        f.write(content)

    old_path = doc.file_path
    doc.filename = file.filename
    doc.file_path = file_path
    doc.file_size = content_size
    doc.file_hash = file_hash
    doc.tags = tags if tags is not None else doc.tags
    doc.status = DocumentStatus.processing
    doc.error_msg = None
    doc.parser_version = "parser-v1"
    doc.chunk_strategy = settings.CHUNK_STRATEGY
    doc.pipeline_version = settings.PIPELINE_VERSION
    await db.commit()
    await db.refresh(doc)

    if old_path and old_path != file_path and os.path.exists(old_path):
        try:
            os.remove(old_path)
        except OSError as exc:
            logger.warning(f"旧文档文件删除失败: {old_path} | {exc}")

    asyncio.create_task(DocumentService.process_document(doc.id, incremental=True))
    return Resp(data=DocumentOut.model_validate(doc), message="文档更新已提交，正在后台进行增量索引")


@router.get("", response_model=PageResp)
async def list_documents(
    kb_id: int,
    page: int = 1,
    page_size: int = 20,
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    from app.api.deps import get_user_kb_ids
    kb_result = await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))
    kb = kb_result.scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    if kb.owner_id != current_user.id and not current_user.is_admin:
        user_kb_ids = await get_user_kb_ids(db, current_user)
        if kb.id not in user_kb_ids:
            raise HTTPException(status_code=403, detail="无权访问该知识库")

    q = select(Document).where(Document.kb_id == kb_id)
    if status:
        q = q.where(Document.status == status)
    total = await db.scalar(select(func.count()).select_from(q.subquery()))
    result = await db.execute(
        q.offset((page - 1) * page_size).limit(page_size).order_by(Document.created_at.desc())
    )
    docs = result.scalars().all()
    return PageResp(data=[DocumentOut.model_validate(d) for d in docs], total=total, page=page, page_size=page_size)


@router.get("/{doc_id}", response_model=Resp)
async def get_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    doc = await _get_doc_or_404(doc_id, db)
    from app.api.deps import get_user_kb_ids
    kb_result = await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id))
    kb = kb_result.scalar_one_or_none()
    if kb and kb.owner_id != current_user.id and not current_user.is_admin:
        user_kb_ids = await get_user_kb_ids(db, current_user)
        if kb.id not in user_kb_ids:
            raise HTTPException(status_code=403, detail="无权访问该文档")
    return Resp(data=DocumentOut.model_validate(doc))


@router.delete("/{doc_id}", response_model=Resp)
async def delete_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    doc = await _get_doc_or_404(doc_id, db)

    # 获取知识库信息用于权限校验
    kb_result = await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id))
    kb = kb_result.scalar_one_or_none()

    # 超级管理员可删除任意知识库的文档
    # 有该知识库权限的用户（通过角色被授予 kb:{id} 权限）也可删除
    # 仅 KB 所有者或超级管理员无权限
    if not current_user.is_admin:
        if kb.owner_id != current_user.id:
            from app.api.deps import get_user_kb_ids
            user_kb_ids = await get_user_kb_ids(db, current_user)
            if doc.kb_id not in user_kb_ids:
                raise HTTPException(status_code=403, detail="无权删除该文档")

    # 删除向量
    from app.db.vector_store import VectorStore
    VectorStore.delete_by_doc_id(doc.kb_id, doc_id)

    # 删除原始文件
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    # 更新知识库文档数
    if kb and kb.doc_count > 0:
        kb.doc_count -= 1

    await db.delete(doc)

    from app.services.document import _invalidate_bm25_cache
    await _invalidate_bm25_cache(doc.kb_id)

    return Resp(message="文档已删除")

# 重新处理失败的文档
@router.post("/{doc_id}/reprocess", response_model=Resp)
async def reprocess_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_permission("kb_manage")),
):
    """重新处理失败的文档"""
    doc = await _get_doc_or_404(doc_id, db)
    doc.status = DocumentStatus.processing
    doc.error_msg = None
    await db.commit()
    asyncio.create_task(DocumentService.process_document(doc_id))
    return Resp(message="已重新提交处理")


async def _get_doc_or_404(doc_id: int, db: AsyncSession) -> Document:
    result = await db.execute(select(Document).where(Document.id == doc_id))
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return doc


@router.get("/{doc_id}/file")
async def serve_doc_file(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user_optional),
):
    """直接返回原始文档/图片文件，供前端预览和下载"""
    doc = await _get_doc_or_404(doc_id, db)

    if current_user is not None:
        from app.api.deps import get_user_kb_ids
        kb_result = await db.execute(
            select(KnowledgeBase).where(KnowledgeBase.id == doc.kb_id)
        )
        kb = kb_result.scalar_one_or_none()
        if kb and kb.owner_id != current_user.id and not current_user.is_admin:
            user_kb_ids = await get_user_kb_ids(db, current_user)
            if kb.id not in user_kb_ids:
                raise HTTPException(status_code=403, detail="无权查看此文档")

    if not os.path.exists(doc.file_path):
        raise HTTPException(status_code=404, detail="文件不存在，请重新上传")

    import mimetypes
    mime_type, _ = mimetypes.guess_type(doc.filename)
    if mime_type is None:
        image_exts = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
        if doc.file_type.lower() in image_exts:
            mime_type = f"image/{doc.file_type.lower()}"
        else:
            mime_type = "application/octet-stream"

    from starlette.responses import FileResponse
    return FileResponse(
        path=doc.file_path,
        filename=doc.filename,
        media_type=mime_type,
    )
