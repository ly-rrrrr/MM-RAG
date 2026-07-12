import gc
import os
import time
from abc import ABC, abstractmethod
from typing import List

from app.core.config import settings
from app.core.logger import logger

_EMBEDDING_DEVICE: str | None = None
_CACHED_MODEL = None
_CACHED_MODEL_NAME: str = ""
_CACHED_PROVIDER = None
_CACHED_PROVIDER_NAME = ""


class BaseEmbeddingProvider(ABC):
    """Embedding Provider 基类，便于后续切换本地模型或 API 模型。"""

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]

    def preload(self):
        return None


def _detect_device() -> str:
    global _EMBEDDING_DEVICE
    if _EMBEDDING_DEVICE is not None:
        return _EMBEDDING_DEVICE
    try:
        import torch
        if torch.cuda.is_available():
            vram_mb = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            logger.info(f"Embedding: CUDA 可用, 显存={vram_mb}MB")
            _EMBEDDING_DEVICE = "cuda"
            return _EMBEDDING_DEVICE
    except Exception:
        pass
    _EMBEDDING_DEVICE = "cpu"
    return _EMBEDDING_DEVICE


def _detect_batch_size() -> int:
    device = _detect_device()
    if device == "cuda":
        try:
            import torch
            vram_mb = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            if vram_mb < 4000:
                return 8
            if vram_mb < 8000:
                return 16
            return 32
        except Exception:
            return 8
    return 4


def _patch_torch_version_check():
    """绕过 transformers 4.57+ 对 torch>=2.6 的硬校验。"""
    try:
        import torch
        from packaging import version as _version
        if _version.parse(torch.__version__) >= _version.parse("2.6"):
            return
        import transformers.modeling_utils
        transformers.modeling_utils.check_torch_load_is_safe = lambda: None
        logger.debug("Embedding: torch 版本校验已绕过")
    except Exception:
        pass


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """本地 SentenceTransformer/BGE Embedding。"""

    def _get_model(self):
        global _CACHED_MODEL, _CACHED_MODEL_NAME
        if _CACHED_MODEL is None or _CACHED_MODEL_NAME != settings.EMBEDDING_MODEL:
            _patch_torch_version_check()

            from sentence_transformers import SentenceTransformer
            from huggingface_hub import try_to_load_from_cache

            model_name = settings.EMBEDDING_MODEL
            device = _detect_device()
            logger.info(f"Embedding 模型首次加载: {model_name} device={device}")

            local_model_path = os.path.abspath(model_name)
            if os.path.isdir(local_model_path):
                config_path = os.path.join(local_model_path, "config.json")
                if not os.path.isfile(config_path):
                    raise FileNotFoundError(f"Embedding local model missing config.json: {local_model_path}")
                _CACHED_MODEL = SentenceTransformer(
                    local_model_path,
                    device=device,
                    local_files_only=True,
                    trust_remote_code=settings.EMBEDDING_TRUST_REMOTE_CODE,
                )
                _CACHED_MODEL_NAME = model_name
                logger.info(f"Embedding local model loaded, device={device}")
                return _CACHED_MODEL

            config_path = try_to_load_from_cache(model_name, "config.json")
            if config_path and os.path.isfile(config_path):
                local_path = os.path.dirname(config_path)
                _CACHED_MODEL = SentenceTransformer(
                    local_path,
                    device=device,
                    local_files_only=True,
                    trust_remote_code=settings.EMBEDDING_TRUST_REMOTE_CODE,
                )
            else:
                _CACHED_MODEL = SentenceTransformer(
                    model_name,
                    device=device,
                    trust_remote_code=settings.EMBEDDING_TRUST_REMOTE_CODE,
                )

            _CACHED_MODEL_NAME = model_name
            logger.info(f"Embedding 模型加载完成, device={device}")
        return _CACHED_MODEL

    def preload(self):
        self._get_model()
        logger.info(f"Embedding 模型 {settings.EMBEDDING_MODEL} 预加载完成")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        t_load = time.perf_counter()
        model = self._get_model()
        load_ms = (time.perf_counter() - t_load) * 1000
        if load_ms > 100:
            logger.info(f"Embedding 模型加载(冷启动): {load_ms:.1f}ms | model={settings.EMBEDDING_MODEL}")
        else:
            logger.debug(f"Embedding 模型获取(复用): {load_ms:.1f}ms | model={settings.EMBEDDING_MODEL}")

        results = []
        batch_size = _detect_batch_size()
        t_encode_total = time.perf_counter()
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            t_batch = time.perf_counter()

            vecs = model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            batch_ms = (time.perf_counter() - t_batch) * 1000
            logger.debug(f"Embedding 批次 {i//batch_size+1} encode: {batch_ms:.1f}ms | batch_size={len(batch)}")
            results.extend(vecs.tolist())
            del vecs
            gc.collect()

        encode_total_ms = (time.perf_counter() - t_encode_total) * 1000
        logger.debug(f"Embedding 总encode耗时: {encode_total_ms:.1f}ms | 总文本数={len(texts)} | batch={batch_size}")
        return results


class OpenAICompatibleEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI-compatible Embedding API。"""

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        from openai import OpenAI

        t_api = time.perf_counter()
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
        response = client.embeddings.create(
            model=settings.OPENAI_EMBEDDING_MODEL,
            input=texts,
        )
        api_ms = (time.perf_counter() - t_api) * 1000
        logger.debug(f"Embedding-OpenAI API调用: {api_ms:.1f}ms | texts={len(texts)}")
        return [item.embedding for item in response.data]


class EmbeddingProviderFactory:
    """根据配置返回 Embedding Provider。"""

    @staticmethod
    def get() -> BaseEmbeddingProvider:
        global _CACHED_PROVIDER, _CACHED_PROVIDER_NAME
        provider_name = settings.EMBEDDING_PROVIDER.lower()
        if provider_name in ("local", "local_bge", "huggingface"):
            provider_name = "sentence_transformer"
        if _CACHED_PROVIDER is not None and _CACHED_PROVIDER_NAME == provider_name:
            return _CACHED_PROVIDER
        if provider_name in ("openai", "api", "openai_compatible"):
            _CACHED_PROVIDER = OpenAICompatibleEmbeddingProvider()
        elif provider_name == "sentence_transformer":
            _CACHED_PROVIDER = SentenceTransformerEmbeddingProvider()
        else:
            raise ValueError(f"不支持的 Embedding Provider: {settings.EMBEDDING_PROVIDER}")
        _CACHED_PROVIDER_NAME = provider_name
        return _CACHED_PROVIDER
