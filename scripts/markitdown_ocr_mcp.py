"""MarkItDown MCP server with local Tesseract OCR.

Launches the ``trsdn-markitdown-mcp`` server, but gives it a MarkItDown
instance with an extra converter that runs before the built-in ones:

* Scanned PDFs: pages with no text layer are rendered and OCR'd with
  Tesseract; pages that do have text keep their own text. PDFs where every
  page already has text fall through to the normal PDF converter.
* Images: text is OCR'd and appended to the usual image metadata output.
  Images with no readable text fall through unchanged.

Requires the ``tesseract`` program (apt: tesseract-ocr plus language packs)
and the ``pytesseract`` and ``pymupdf`` Python packages. If Tesseract is not
installed, the server still runs and simply converts without OCR.

Environment variables:
    MARKITDOWN_OCR_LANG  Tesseract languages, e.g. "eng+fra". Defaults to
                         whichever of eng and fra are installed.
    MARKITDOWN_OCR_DPI   Render resolution for scanned PDF pages (default 300).
"""

from __future__ import annotations

import io
import logging
import os
import sys
from typing import Any, BinaryIO

from markitdown import (
    DocumentConverter,
    DocumentConverterResult,
    MarkItDown,
    StreamInfo,
)

logger = logging.getLogger("markitdown-ocr")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
# A page with fewer characters than this in its text layer is treated as scanned.
MIN_TEXT_CHARS = 20


def _tesseract_langs() -> str | None:
    """Return the Tesseract language string, or None if Tesseract is unusable."""
    try:
        import pytesseract

        available = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # binary missing or pytesseract not installed
        logger.warning("OCR disabled: Tesseract not available (%s)", exc)
        return None
    wanted = os.environ.get("MARKITDOWN_OCR_LANG")
    if wanted:
        return wanted
    langs = [lang for lang in ("eng", "fra") if lang in available]
    return "+".join(langs) if langs else None


class TesseractOcrConverter(DocumentConverter):
    """OCR for scanned PDFs and for images, using local Tesseract."""

    def __init__(self, langs: str) -> None:
        self.langs = langs
        self.dpi = int(os.environ.get("MARKITDOWN_OCR_DPI", "300"))

    @staticmethod
    def _kind(stream_info: StreamInfo) -> str | None:
        ext = (stream_info.extension or "").lower()
        mime = (stream_info.mimetype or "").lower()
        if ext == ".pdf" or mime == "application/pdf":
            return "pdf"
        if ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
            return "image"
        return None

    def accepts(self, file_stream: BinaryIO, stream_info: StreamInfo, **kwargs: Any) -> bool:
        return self._kind(stream_info) is not None

    def _ocr(self, image: Any) -> str:
        import pytesseract

        return pytesseract.image_to_string(image, lang=self.langs).strip()

    def convert(
        self, file_stream: BinaryIO, stream_info: StreamInfo, **kwargs: Any
    ) -> DocumentConverterResult | None:
        data = file_stream.read()
        if self._kind(stream_info) == "pdf":
            return self._convert_pdf(data)
        return self._convert_image(data, stream_info, **kwargs)

    def _convert_pdf(self, data: bytes) -> DocumentConverterResult | None:
        import pymupdf
        from PIL import Image

        doc = pymupdf.open(stream=data, filetype="pdf")
        texts = [page.get_text().strip() for page in doc]
        if all(len(t) >= MIN_TEXT_CHARS for t in texts):
            return None  # has a text layer everywhere: let the built-in converter run

        parts = []
        for number, (page, text) in enumerate(zip(doc, texts), start=1):
            if len(text) < MIN_TEXT_CHARS:
                pix = page.get_pixmap(dpi=self.dpi)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                ocr_text = self._ocr(image)
                text = ocr_text if len(ocr_text) > len(text) else text
            parts.append(f"<!-- Page {number} -->\n\n{text}")
        return DocumentConverterResult(markdown="\n\n".join(parts).strip())

    def _convert_image(
        self, data: bytes, stream_info: StreamInfo, **kwargs: Any
    ) -> DocumentConverterResult | None:
        from PIL import Image

        try:
            ocr_text = self._ocr(Image.open(io.BytesIO(data)))
        except Exception as exc:
            logger.warning("OCR failed for image: %s", exc)
            return None
        if not ocr_text:
            return None  # nothing readable: keep the normal image output

        # Keep the built-in metadata output (EXIF etc.) and add the OCR text.
        base = ""
        try:
            from markitdown.converters import ImageConverter

            result = ImageConverter().convert(io.BytesIO(data), stream_info, **kwargs)
            base = result.markdown.strip() if result else ""
        except Exception:
            pass
        markdown = f"{base}\n\n# Text (OCR)\n\n{ocr_text}" if base else ocr_text
        return DocumentConverterResult(markdown=markdown.strip())


def make_markitdown(*args: Any, **kwargs: Any) -> MarkItDown:
    md = MarkItDown(*args, **kwargs)
    langs = _tesseract_langs()
    if langs:
        # Negative priority: tried before every built-in converter.
        md.register_converter(TesseractOcrConverter(langs), priority=-1.0)
        logger.info("OCR enabled with Tesseract languages: %s", langs)
    return md


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    from markitdown_mcp import server

    server.MarkItDown = make_markitdown  # server builds its converter via this name
    server.main()


if __name__ == "__main__":
    main()
