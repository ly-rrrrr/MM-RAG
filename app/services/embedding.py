from typing import List

from app.services.providers.embedding import EmbeddingProviderFactory


class EmbeddingService:
    """Embedding 服务门面。

    上层代码继续调用 EmbeddingService，具体模型由 Provider 工厂选择。
    """

    @classmethod
    def embed_texts(cls, texts: List[str]) -> List[List[float]]:
        return EmbeddingProviderFactory.get().embed_texts(texts)

    @classmethod
    def embed_query(cls, query: str) -> List[float]:
        return EmbeddingProviderFactory.get().embed_query(query)

    @classmethod
    def preload_model(cls):
        EmbeddingProviderFactory.get().preload()
