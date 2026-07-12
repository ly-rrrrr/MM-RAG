from typing import List

from app.parsers.base import BaseParser, ParsedDocument, ParsedPage, ContentBlock


class PDFParser(BaseParser):
    """PDF 解析器：提取正文、表格、图片 OCR 文本和 VLM 图片描述。"""

    def parse(self, file_path: str) -> ParsedDocument:
        import fitz

        doc = ParsedDocument()
        pdf = fitz.open(file_path)
        prev_last_block = None  # 用于跨页表格合并

        for page_num, page in enumerate(pdf, start=1):
            blocks = []

            # 1. 纯文本
            text = self.clean_text(page.get_text("text"))
            if text:
                blocks.append(ContentBlock(type="text", content=text))

            # 2. 表格，转成 pipe 文本，便于后续 chunk 和引用
            table_contents = self._extract_tables(page)
            for tbl_text in table_contents:
                blocks.append(ContentBlock(type="table", content=tbl_text))

            # 3. 嵌入图片：OCR 抽文字，VLM caption 补充语义描述
            blocks.extend(self._extract_image_blocks(page))

            # 4. 跨页表格合并：上一页最后一块和当前页第一块均为 table 时合并
            if prev_last_block and prev_last_block.type == "table" and blocks and blocks[0].type == "table":
                prev_last_block.content += "\n" + blocks.pop(0).content

            page_content = self.clean_text("\n\n".join(b.content for b in blocks))
            if page_content or blocks:
                doc.pages.append(ParsedPage(
                    page_num=page_num,
                    content=page_content,
                    blocks=blocks,
                ))

            prev_last_block = blocks[-1] if blocks else None

        doc.metadata["total_pages"] = len(pdf)
        pdf.close()
        return doc

    def _extract_tables(self, page) -> List[str]:
        """提取页面表格，返回每张表的 pipe 文本。"""
        try:
            tables = page.find_tables()
            if not tables or not tables.tables:
                return []
            results = []
            for tbl in tables.tables:
                rows = []
                for row in tbl.extract():
                    cells = [str(cell).strip() if cell is not None else "" for cell in row]
                    rows.append(" | ".join(cells))
                if rows:
                    results.append("\n".join(rows))
            return results
        except Exception:
            return []

    def _extract_image_blocks(self, page) -> List[ContentBlock]:
        """提取页面嵌入图片的 OCR 文本和 VLM 语义描述。"""
        try:
            images = page.get_images(full=True)
            if not images:
                return []

            import os
            import tempfile
            from app.services.ocr import OCRService

            results = []
            for img in images:
                xref = img[0]
                base_image = page.parent.extract_image(xref)
                if not base_image or not base_image.get("image"):
                    continue

                suffix = "." + (base_image.get("ext") or "png")
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(base_image["image"])
                        tmp_path = tmp.name

                    text = OCRService.clean_text(OCRService.recognize(tmp_path))
                    if text and len(text) > 2:
                        results.append(ContentBlock(type="image_text", content=text))

                    caption = OCRService.clean_text(OCRService.caption(tmp_path))
                    if caption and len(caption) > 2:
                        results.append(ContentBlock(type="image_caption", content=caption))
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

            return results
        except Exception:
            return []
