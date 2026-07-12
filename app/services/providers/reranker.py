import math
import time
from abc import ABC, abstractmethod
from typing import List, Tuple

from app.core.config import settings
from app.core.logger import logger

try:
    from FlagEmbedding import FlagReranker
    _FLAG_EMBEDDING_AVAILABLE = True
except ImportError:
    FlagReranker = None
    _FLAG_EMBEDDING_AVAILABLE = False

_cached_reranker = None
_cached_reranker_model: str = ""
_cached_provider = None
_cached_provider_name = ""


class BaseRerankerProvider(ABC):
    """Reranker Provider 基类。"""

    def preload(self):
        return None

    @abstractmethod
    def rerank(self, query: str, candidates: List[Tuple[str, str]]) -> List[float]:
        raise NotImplementedError


class LocalBGERerankerProvider(BaseRerankerProvider):
    """本地 BGE Cross-Encoder Reranker。"""

    def _get_reranker(self):
        global _cached_reranker, _cached_reranker_model
        if not _FLAG_EMBEDDING_AVAILABLE:
            raise RuntimeError("FlagEmbedding 未安装，请执行: pip install FlagEmbedding")
        model_name = settings.RERANK_MODEL
        if _cached_reranker is None or _cached_reranker_model != model_name:
            logger.info(f"Reranker 模型首次加载: {model_name}")
            try:
                _cached_reranker = FlagReranker(model_name, use_fp16=False, local_files_only=True)
                logger.info("Reranker 模型从本地缓存加载完成")
            except Exception:
                logger.info("Reranker 本地缓存未命中，尝试从 Hub 下载...")
                _cached_reranker = FlagReranker(model_name, use_fp16=False)
                logger.info("Reranker 模型下载并加载完成")
            _cached_reranker_model = model_name
        return _cached_reranker

    def preload(self):
        self._get_reranker()
        logger.info(f"Reranker 模型 {settings.RERANK_MODEL} 预加载完成")

    def rerank(self, query: str, candidates: List[Tuple[str, str]]) -> List[float]:
        if not candidates:
            return []

        reranker = self._get_reranker()
        pairs = [[query, text] for _, text in candidates]
        t0 = time.perf_counter()
        logits = reranker.compute_score(pairs, batch_size=8)
        elapsed = (time.perf_counter() - t0) * 1000

        if isinstance(logits, float):
            logits = [logits]
        scores = [1.0 / (1.0 + math.exp(-s)) for s in logits]
        logger.debug(f"Reranker 精排: {elapsed:.1f}ms | candidates={len(candidates)} | "
                     f"scores={[round(s, 4) for s in scores]}")
        return scores


class RerankerProviderFactory:
    """根据配置返回 Reranker Provider。"""

    @staticmethod
    def get() -> BaseRerankerProvider:
        global _cached_provider, _cached_provider_name
        provider_name = settings.RERANK_PROVIDER.lower()
        if _cached_provider is not None and _cached_provider_name == provider_name:
            return _cached_provider
        if provider_name == "local_bge":
            _cached_provider = LocalBGERerankerProvider()
        else:
            raise ValueError(f"不支持的 Reranker Provider: {settings.RERANK_PROVIDER}")
        _cached_provider_name = provider_name
        return _cached_provider
