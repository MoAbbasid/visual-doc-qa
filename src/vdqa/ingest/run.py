"""Ingestion: render each page (PyMuPDF, 150 dpi), parse it (Docling, model service), embed it (EVIE, model
service), then save the page index and the page records."""
import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from vdqa import tracing
from vdqa.pipeline.index import collection_dir, index_path, save_index

DPI = 150
EMBED_BATCH = 8


@dataclass
class DocSpec:
    pdf_path: Path
    pid_prefix: str
    file_label: str
    report: int | None = None
    week_ending: str | None = None

    def label(self, page: int) -> str:
        if self.report is not None:
            from vdqa.ingest.builtins import sitrep_label
            return sitrep_label(self.report, self.week_ending, page)
        return f"{self.file_label} (page {page})"


def ingest(models, store, collection_id: str, docs: list[DocSpec], data_dir: Path, progress) -> dict:
    store.clear_collection_content(collection_id)
    pages_dir = collection_dir(data_dir, collection_id) / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    counts = [pymupdf.open(d.pdf_path).page_count for d in docs]
    total = sum(counts)
    pids, images, done = [], [], 0
    with tracing.span("render", pages=total) as sp:
        t0 = time.perf_counter()
        for d, n in zip(docs, counts):
            pdf = pymupdf.open(d.pdf_path)
            for p in range(1, n + 1):
                done += 1
                progress.stage("rendering", done, total)
                pid = f"{d.pid_prefix}:{p}"
                img = pages_dir / f"{pid.replace(':', '_')}.png"
                pdf[p - 1].get_pixmap(dpi=DPI).save(img)
                pids.append(pid)
                images.append(img)
        sp.set(seconds=round(time.perf_counter() - t0, 2))

    texts = []
    for i, (d, n) in enumerate(zip(docs, counts)):
        progress.stage("parsing", i + 1, len(docs))
        with tracing.span("parse", pages=n, document=d.file_label) as sp:
            t0 = time.perf_counter()
            texts += models.parse(Path(d.pdf_path).read_bytes(), n)
            sp.set(seconds=round(time.perf_counter() - t0, 2))

    embs = []
    for i in range(0, total, EMBED_BATCH):
        progress.stage("embedding", min(i + EMBED_BATCH, total), total)
        batch = images[i:i + EMBED_BATCH]
        with tracing.span("embed_pages", pages=len(batch)) as sp:
            t0 = time.perf_counter()
            embs += models.embed_pages([p.read_bytes() for p in batch])
            sp.set(seconds=round(time.perf_counter() - t0, 2))

    save_index(index_path(data_dir, collection_id), pids, embs)
    rows, k = [], 0
    for d, n in zip(docs, counts):
        store.add_document(d.pid_prefix, collection_id, d.file_label, str(d.pdf_path), n)
        for p in range(1, n + 1):
            rows.append((pids[k], d.pid_prefix, p, d.label(p), texts[k], str(images[k])))
            k += 1
    store.add_pages(collection_id, rows)
    return {"collection_id": collection_id, "documents": len(docs), "pages": total}
