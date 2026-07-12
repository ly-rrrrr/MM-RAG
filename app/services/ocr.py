from app.services.providers.vision import OCRProviderFactory, VLMCaptionProviderFactory, clean_ocr_text


class OCRService:
    """OCR 服务门面，具体实现由 Vision Provider 工厂选择。"""

    @staticmethod
    def clean_text(text: str) -> str:
        return clean_ocr_text(text)

    @classmethod
    def recognize(cls, image_path: str) -> str:
        return OCRProviderFactory.get().recognize(image_path)

    @classmethod
    def caption(cls, image_path: str) -> str:
        return VLMCaptionProviderFactory.get().caption(image_path)
