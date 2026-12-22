"""Pages of one collection: label, parsed text and page image. Same rules as qa.Corpus in the notebook."""
import io
import re
from dataclasses import dataclass

from PIL import Image

from vdqa.pipeline.prompts import MAX_TEXT_CHARS


@dataclass
class PageRecord:
    page_id: str
    label: str
    text: str
    image_path: str


class Corpus:
    def __init__(self, pages: list[PageRecord]):
        self.pages = {p.page_id: p for p in pages}

    def label(self, pid: str) -> str:
        return self.pages[pid].label

    def text(self, pid: str, max_chars: int = MAX_TEXT_CHARS) -> str:
        t = self.pages[pid].text or ""
        t = re.sub(r"-{4,}", "---", re.sub(r"[ \t]{2,}", " ", t))  # table padding only costs tokens
        return t[:max_chars]

    def image_png(self, pid: str, max_tokens: int | None = None) -> bytes:
        im = Image.open(self.pages[pid].image_path).convert("RGB")
        if max_tokens:
            cap = max_tokens * 32 * 32
            if im.width * im.height > cap:
                s = (cap / (im.width * im.height)) ** 0.5
                im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
