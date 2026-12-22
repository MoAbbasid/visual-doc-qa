"""Checks for an uploaded file, before it is saved or queued."""
import pymupdf

MAX_BYTES = 30 * 1024 * 1024
MAX_PAGES = 50


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def check_pdf(data: bytes) -> int:
    """Return the page count, or raise UploadError with the HTTP status."""
    if len(data) > MAX_BYTES:
        raise UploadError(413, "the file is larger than 30 MB")
    if not data.startswith(b"%PDF-"):
        raise UploadError(415, "the file is not a PDF")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise UploadError(422, "broken PDF") from None
    if doc.needs_pass or doc.is_encrypted:
        raise UploadError(422, "the PDF is encrypted")
    if doc.page_count == 0:
        raise UploadError(422, "broken PDF")
    if doc.page_count > MAX_PAGES:
        raise UploadError(422, f"the PDF has {doc.page_count} pages; the limit is {MAX_PAGES}")
    return doc.page_count
