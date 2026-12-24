"""Snapshots of the built-in collections, in a folder on a volume (VDQA_SNAPSHOT_DIR; on Modal the volume vdqa-data).
A snapshot is the saved result of one finished ingest: the PDFs, the page images, the page index and the page records.
The first start saves it. A later start copies it back to the data dir, with no model work.
meta.json is written last, so a snapshot that was not fully written is never used."""
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from vdqa import __version__
from vdqa.ingest.run import DPI
from vdqa.pins import EVIE_REVISION
from vdqa.pipeline.index import collection_dir, index_path

log = logging.getLogger("vdqa.snapshots")

SNAPSHOT_FORMAT = 1  # change it when the files of a snapshot change


def snapshot_label() -> str:
    """Changes when the result of an ingest changes: package version, EVIE revision, render DPI, snapshot format."""
    return f"{__version__}|evie-{EVIE_REVISION[:7]}|dpi-{DPI}|format-{SNAPSHOT_FORMAT}"


def _meta(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "meta.json").read_text())
    except (OSError, ValueError):
        return None


def usable(snapshot_dir: Path | None, cid: str, rebuild: bool) -> bool:
    if snapshot_dir is None or rebuild:
        return False
    meta = _meta(Path(snapshot_dir) / cid)
    return meta is not None and meta.get("label") == snapshot_label()


def save(store, data_dir: Path, snapshot_dir: Path, cid: str) -> int:
    """Replace the snapshot of a ready collection. Returns the number of pages saved."""
    rows = store.export_rows(cid)
    dst = Path(snapshot_dir) / cid
    (dst / "meta.json").unlink(missing_ok=True)  # first, so a save that stops halfway leaves no meta.json
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "pdfs").mkdir(parents=True)
    (dst / "pages").mkdir()
    docs = []
    for d in rows["documents"]:
        pdf = Path(d["pdf_path"])
        shutil.copyfile(pdf, dst / "pdfs" / pdf.name)
        docs.append({"id": d["id"], "label": d["file_label"], "pdf": f"pdfs/{pdf.name}", "pages": d["pages"]})
    sizes = {p.name: p.stat().st_size for p in (dst / "pdfs").glob("*.pdf")}
    (dst / "pdfs.json").write_text(json.dumps(sizes))  # after the copy: seed_pdfs trusts only complete PDF folders
    pages = []
    for p in rows["pages"]:
        img = Path(p["image_path"])
        shutil.copyfile(img, dst / "pages" / img.name)
        pages.append({"page_id": p["page_id"], "document_id": p["document_id"], "page_no": p["page_no"],
                      "label": p["label"], "text": p["text"], "image": f"pages/{img.name}"})
    shutil.copyfile(index_path(data_dir, cid), dst / "index.npz")
    (dst / "records.json").write_text(json.dumps({"documents": docs, "pages": pages}))
    version = store.get_collection(cid)["version"]
    (dst / "meta.json").write_text(json.dumps({"label": snapshot_label(), "version": version,
                                               "documents": len(docs), "pages": len(pages)}))
    log.info("snapshot saved: %s (%d pages)", cid, len(pages))
    return len(pages)


def restore(store, data_dir: Path, snapshot_dir: Path, cid: str, progress) -> dict:
    """Copy a snapshot to the data dir and add its rows, with paths in this data dir. Then the collection is ready."""
    t0 = time.monotonic()
    src = Path(snapshot_dir) / cid
    meta = _meta(src)
    records = json.loads((src / "records.json").read_text())
    _check(src, meta, records)
    cdir = collection_dir(data_dir, cid)
    store.clear_collection_content(cid)
    shutil.rmtree(cdir, ignore_errors=True)
    (cdir / "pages").mkdir(parents=True)
    shutil.copytree(src / "pdfs", cdir / "pdfs")
    total = len(records["pages"])
    for i, p in enumerate(records["pages"], 1):
        progress.stage("restoring", i, total)
        shutil.copyfile(src / p["image"], cdir / p["image"])
    shutil.copyfile(src / "index.npz", index_path(data_dir, cid))
    for d in records["documents"]:
        store.add_document(d["id"], cid, d["label"], str(cdir / d["pdf"]), d["pages"])
    store.add_pages(cid, [(p["page_id"], p["document_id"], p["page_no"], p["label"], p["text"], str(cdir / p["image"]))
                          for p in records["pages"]])
    store.set_collection_status(cid, "ready", version=meta["version"])
    log.info("snapshot restored: %s (%d pages) in %.1f s", cid, total, time.monotonic() - t0)
    return {"collection_id": cid, "documents": len(records["documents"]), "pages": total, "restored": True}


def _check(src: Path, meta: dict, records: dict) -> None:
    """Raise if the snapshot files do not agree with each other (the worker then ingests again)."""
    with np.load(src / "index.npz") as index:
        index_ids = [str(p) for p in index["page_ids"]]
    page_ids = [p["page_id"] for p in records["pages"]]
    if len(records["documents"]) != meta["documents"] or len(page_ids) != meta["pages"] or index_ids != page_ids:
        raise ValueError(f"snapshot files do not agree: {src}")


def seed_pdfs(snapshot_dir: Path | None, cid: str, dest: Path) -> int:
    """Copy the saved PDFs of a collection to dest, so a rebuild does not download them again.
    Only a complete folder is used: every file in pdfs.json, with its size. Else nothing is copied."""
    folder = Path(snapshot_dir) / cid if snapshot_dir else None
    try:
        sizes = json.loads((folder / "pdfs.json").read_text())
    except (TypeError, OSError, ValueError):
        return 0
    pdfs = [folder / "pdfs" / name for name in sorted(sizes)]
    if not all(p.is_file() and p.stat().st_size == sizes[p.name] for p in pdfs):
        log.warning("snapshot PDFs of %s are not complete; a rebuild downloads them", cid)
        return 0
    if pdfs:
        dest.mkdir(parents=True, exist_ok=True)
    for p in pdfs:
        shutil.copyfile(p, dest / p.name)
    return len(pdfs)
