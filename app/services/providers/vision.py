import os
import re
import time
from abc import ABC, abstractmethod
from typing import Optional

from PIL import Image
from rapidocr import RapidOCR

from app.core.config import settings
from app.core.logger import logger

_cached_ocr_provider = None
_cached_ocr_provider_name = ""
_cached_caption_provider = None
_cached_caption_provider_name = ""


class BaseOCRProvider(ABC):
    """OCR Provider 基类。"""

    @abstractmethod
    def recognize(self, image_path: str) -> str:
        raise NotImplementedError


class BaseVLMCaptionProvider(ABC):
    """VLM Caption Provider 基类：把图片/页面截图转成可入库的语义描述。"""

    @abstractmethod
    def caption(self, image_path: str, prompt: Optional[str] = None) -> str:
        raise NotImplementedError


def clean_ocr_text(text: str) -> str:
    """清洗 OCR 文本：去控制字符、规范空白、合并空行。"""
    if not text:
        return ""

    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)

    raw_lines = text.splitlines()
    cleaned = []
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            cleaned.append("")
        else:
            cleaned.append(re.sub(r" +", " ", line))

    while cleaned and cleaned[0] == "":
        cleaned.pop(0)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()

    merged = []
    for line in cleaned:
        if line == "":
            if merged and merged[-1] != "":
                merged.append("")
        else:
            merged.append(line)

    while merged and merged[-1] == "":
        merged.pop()

    return "\n".join(merged).strip()


def _validate_image(image_path: str):
    if not os.path.exists(image_path):
        raise ValueError(f"图片文件不存在: {image_path}")
    if os.path.getsize(image_path) == 0:
        raise ValueError("图片文件为空")
    try:
        img = Image.open(image_path)
        img.verify()
        img = Image.open(image_path)
        if img.size[0] < 10 or img.size[1] < 10:
            raise ValueError("图片文件无效")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"图片文件无效: {e}")


class RapidOCRProvider(BaseOCRProvider):
    """RapidOCR 本地识别。"""

    _engine = None

    @classmethod
    def get_engine(cls) -> RapidOCR:
        if cls._engine is None:
            logger.info("初始化 RapidOCR 识别器（中英文）")
            cls._engine = RapidOCR()
            logger.info("RapidOCR 识别器初始化完成")
        return cls._engine

    def recognize(self, image_path: str) -> str:
        _validate_image(image_path)
        try:
            engine = self.get_engine()
            t0 = time.perf_counter()
            output = engine(image_path)
            elapsed = time.perf_counter() - t0

            if output is None or not hasattr(output, "txts"):
                logger.warning(f"RapidOCR 未识别到任何内容: {image_path}")
                raise ValueError("图片中未识别到文字内容")

            txts = output.txts
            if not txts:
                logger.warning(f"RapidOCR 未识别到任何内容: {image_path}")
                raise ValueError("图片中未识别到文字内容")

            raw_text = " ".join(str(t) for t in txts)
            cleaned = clean_ocr_text(raw_text)
            if not cleaned:
                logger.warning(f"RapidOCR 清洗后文本为空: {image_path}")
                raise ValueError("图片中未识别到文字内容")

            model_elapsed = getattr(output, "elapse", elapsed)
            logger.info(f"RapidOCR 识别完成，提取文字 {len(cleaned)} 字符，耗时 {model_elapsed:.3f}s")
            return cleaned
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"RapidOCR 处理异常: {e}")
            raise ValueError(f"OCR 处理失败: {e}")


class DeepSeekOCRLocalProvider(BaseOCRProvider):
    """DeepSeek-OCR 本地 Provider 占位。

    DeepSeek-OCR 不是标准 SentenceTransformer 文本向量模型。
    在确认模型仓库的官方 processor/model class 前，不写不可靠的伪实现。
    """

    def recognize(self, image_path: str) -> str:
        _validate_image(image_path)
        raise NotImplementedError(
            "DeepSeek-OCR 本地推理尚未接入：请先确认 HuggingFace 仓库的官方调用脚本、processor 和 model class。"
        )


class DisabledVLMCaptionProvider(BaseVLMCaptionProvider):
    """关闭 VLM caption 时返回空描述。"""

    def caption(self, image_path: str, prompt: Optional[str] = None) -> str:
        return ""


class OpenAICompatibleVLMCaptionProvider(BaseVLMCaptionProvider):
    """OpenAI-compatible 视觉模型调用，适配 Qwen2.5-VL 等 API 模型。"""

    def caption(self, image_path: str, prompt: Optional[str] = None) -> str:
        _validate_image(image_path)
        if not settings.VLM_CAPTION_ENABLED:
            return ""

        import base64
        import mimetypes
        from openai import OpenAI

        api_key = settings.VLM_CAPTION_API_KEY or settings.OPENAI_API_KEY
        base_url = settings.VLM_CAPTION_BASE_URL or settings.OPENAI_BASE_URL
        if not api_key:
            raise ValueError("VLM caption 未配置 API Key")

        mime_type, _ = mimetypes.guess_type(image_path)
        mime_type = mime_type or "image/png"
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        client = OpenAI(api_key=api_key, base_url=base_url)
        user_prompt = prompt or settings.VLM_CAPTION_PROMPT
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=settings.VLM_CAPTION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                        },
                    ],
                }
            ],
            temperature=0,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        text = response.choices[0].message.content if response.choices else ""
        text = clean_ocr_text(text or "")
        logger.info(f"VLM caption 完成: model={settings.VLM_CAPTION_MODEL} chars={len(text)} elapsed={elapsed:.1f}ms")
        return text


class OCRProviderFactory:
    """根据配置返回 OCR Provider。"""

    @staticmethod
    def get() -> BaseOCRProvider:
        global _cached_ocr_provider, _cached_ocr_provider_name
        provider_name = settings.OCR_PROVIDER.lower()
        if _cached_ocr_provider is not None and _cached_ocr_provider_name == provider_name:
            return _cached_ocr_provider
        if provider_name == "rapidocr":
            _cached_ocr_provider = RapidOCRProvider()
        elif provider_name in ("deepseek_ocr", "deepseek_ocr_local"):
            _cached_ocr_provider = DeepSeekOCRLocalProvider()
        else:
            raise ValueError(f"不支持的 OCR Provider: {settings.OCR_PROVIDER}")
        _cached_ocr_provider_name = provider_name
        return _cached_ocr_provider


class VLMCaptionProviderFactory:
    """根据配置返回 VLM Caption Provider。"""

    @staticmethod
    def get() -> BaseVLMCaptionProvider:
        global _cached_caption_provider, _cached_caption_provider_name
        provider_name = settings.VLM_CAPTION_PROVIDER.lower()
        if not settings.VLM_CAPTION_ENABLED:
            provider_name = "disabled"
        if _cached_caption_provider is not None and _cached_caption_provider_name == provider_name:
            return _cached_caption_provider
        if provider_name == "disabled":
            _cached_caption_provider = DisabledVLMCaptionProvider()
        elif provider_name in ("openai", "openai_compatible", "aihubmix"):
            _cached_caption_provider = OpenAICompatibleVLMCaptionProvider()
        else:
            raise ValueError(f"不支持的 VLM Caption Provider: {settings.VLM_CAPTION_PROVIDER}")
        _cached_caption_provider_name = provider_name
        return _cached_caption_provider
