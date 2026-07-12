import hashlib


def sha256_text(text: str) -> str:
    """计算文本哈希，用于 chunk 级增量索引。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """计算文件哈希，用于文档级增量索引。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def pipeline_signature(settings) -> str:
    """索引流水线签名：任一关键策略变化都应触发重建。"""
    return "|".join([
        settings.PIPELINE_VERSION,
        settings.CHUNK_STRATEGY,
        settings.EMBEDDING_PROVIDER,
        settings.EMBEDDING_MODEL,
        settings.OCR_PROVIDER,
        settings.OCR_MODEL,
        str(settings.VLM_CAPTION_ENABLED),
        settings.VLM_CAPTION_PROVIDER,
        settings.VLM_CAPTION_MODEL,
    ])
