"""Highlight the answer value on a page. Copied from the notebook demo cell (numbers only, exact matches)."""
import io
import re

import pymupdf
from PIL import Image, ImageDraw


def number_variants(value):
    """'4449507' -> ['4 449 507', '4,449,507', ...]; '-3.5' -> ['-3.5', '–3.5', '3.5']. Only numbers are highlighted."""
    v = (value or "").strip().rstrip("%").replace(",", "").replace(" ", "").replace(" ", "").replace(" ", "")
    if not re.fullmatch(r"[-–]?\d+(\.\d+)?", v):
        return []
    core = v.lstrip("-–")
    ip, _, dp = core.partition(".")
    out = {core}
    if len(ip) > 3:
        grouped = f"{int(ip):,}" + ("." + dp if dp else "")
        out |= {grouped, grouped.replace(",", " "), grouped.replace(",", " "), grouped.replace(",", " ")}
    if len(core) < 2:  # a single digit would match everywhere
        return []
    return sorted(out, key=len, reverse=True)


def highlight_page(pdf_path, page_no, value, dpi=150):
    """Render one PDF page with every exact occurrence of the answer value boxed, as PNG bytes; None if nothing matched."""
    doc = pymupdf.open(pdf_path)
    page = doc[page_no - 1]
    hits = []
    for s in number_variants(value):
        for r in page.search_for(s):
            around = page.get_textbox(pymupdf.Rect(r.x0 - 6, r.y0, r.x1 + 6, r.y1))
            if re.search(rf"(?<![\d.,]){re.escape(s)}(?![\d]|[.,]\d)", around) and not any(r.intersects(h) for h in hits):
                hits.append(r)
    if not hits:
        return None
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    k = dpi / 72
    for r in hits[:6]:
        box = [r.x0 * k - 4, r.y0 * k - 3, r.x1 * k + 4, r.y1 * k + 3]
        draw.rectangle(box, fill=(250, 204, 21, 90), outline=(220, 38, 38, 255), width=3)
    out = io.BytesIO()
    Image.alpha_composite(img, layer).convert("RGB").save(out, format="PNG")
    return out.getvalue()
