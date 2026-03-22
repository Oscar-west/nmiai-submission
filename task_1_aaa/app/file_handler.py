import base64
import logging

from app.models import FileAttachment

logger = logging.getLogger(__name__)


def extract_file_contents(files: list[FileAttachment]) -> str:
    """Extract text content from file attachments for the prompt."""
    if not files:
        return ""

    parts = []
    for f in files:
        raw = base64.b64decode(f.content_base64)

        if f.mime_type == "application/pdf":
            text = _extract_pdf_text(raw)
            parts.append(f"[File: {f.filename}]\n{text}")
        elif f.mime_type.startswith("image/"):
            # Images are handled separately as vision input in planner.py
            parts.append(f"[Image: {f.filename} — included as image input]")
        elif f.mime_type == "text/csv" or f.filename.endswith(".csv"):
            try:
                text = raw.decode("utf-8")
                parts.append(f"[File: {f.filename}]\n{text}")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
                parts.append(f"[File: {f.filename}]\n{text}")
        else:
            try:
                text = raw.decode("utf-8")
                parts.append(f"[File: {f.filename}]\n{text}")
            except UnicodeDecodeError:
                parts.append(f"[Binary file: {f.filename} — could not extract text]")

    return "\n\n".join(parts)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from a PDF using PyMuPDF."""
    try:
        import pymupdf

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        text_parts = []
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        return "\n".join(text_parts)
    except Exception as e:
        logger.warning(f"PDF text extraction failed: {e}")
        return f"[PDF text extraction failed: {e}]"


def get_image_content_blocks(files: list[FileAttachment]) -> list[dict]:
    """Return Claude vision content blocks for image attachments."""
    blocks = []
    for f in files:
        if f.mime_type.startswith("image/"):
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": f.mime_type,
                        "data": f.content_base64,
                    },
                }
            )
    return blocks


def get_gemini_image_parts(files: list[FileAttachment]) -> list:
    """Return Gemini Part objects for image attachments."""
    from google.genai import types

    parts = []
    for f in files:
        if f.mime_type.startswith("image/"):
            image_bytes = base64.b64decode(f.content_base64)
            parts.append(types.Part.from_bytes(data=image_bytes, mime_type=f.mime_type))
    return parts
