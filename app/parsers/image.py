from app.parsers.base import BaseParser, ParsedDocument, ParsedPage, ContentBlock
from app.services.ocr import OCRService
from app.core.logger import logger


class ImageParser(BaseParser):
    """图片解析器：OCR 提取文字，VLM caption 补充图像语义描述。"""

    def parse(self, file_path: str) -> ParsedDocument:
        logger.info(f"开始解析图片: {file_path}")
        blocks = []

        text = OCRService.recognize(file_path)
        if text:
            blocks.append(ContentBlock(type="image_text", content=text))

        caption = OCRService.caption(file_path)
        if caption:
            blocks.append(ContentBlock(type="image_caption", content=caption))

        content = "\n\n".join(block.content for block in blocks)
        return ParsedDocument(
            pages=[ParsedPage(page_num=1, content=content, blocks=blocks)],
            metadata={"parser": "image_ocr_vlm"},
        )
