from typing import List, Tuple

from app.services.providers.reranker import RerankerProviderFactory


class RerankerService:
    """Reranker 服务门面，保持现有调用方式不变。"""

    @classmethod
    def preload(cls):
        RerankerProviderFactory.get().preload()

    @classmethod
    def rerank(
        cls,
        query: str,
        candidates: List[Tuple[str, str]],
    ) -> List[float]:
        return RerankerProviderFactory.get().rerank(query, candidates)
