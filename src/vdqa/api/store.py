"""SQLite store for collections, documents, pages and jobs. One connection, one lock."""
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from vdqa.pipeline.corpus import PageRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections(id TEXT PRIMARY KEY, name TEXT, builtin INTEGER, status TEXT,
    version TEXT, error TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, collection_id TEXT, file_label TEXT, pdf_path TEXT,
    pages INTEGER);
CREATE TABLE IF NOT EXISTS pages(page_id TEXT PRIMARY KEY, collection_id TEXT, document_id TEXT, page_no INTEGER,
    label TEXT, text TEXT, image_path TEXT);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, stage TEXT, done INTEGER, total INTEGER,
    partial_json TEXT, request_json TEXT, result_json TEXT, error TEXT, created_at REAL, started_at REAL,
    finished_at REAL);
CREATE INDEX IF NOT EXISTS pages_by_collection ON pages(collection_id);
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


class Store:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)

    def _q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def _x(self, sql: str, args=()) -> int:
        with self.lock:
            return self.db.execute(sql, args).rowcount

    # collections
    def create_collection(self, cid: str, name: str, builtin: bool, status: str = "ingesting") -> None:
        self._x("INSERT INTO collections VALUES (?,?,?,?,?,?,?)", (cid, name, int(builtin), status, None, None, time.time()))

    def get_collection(self, cid: str) -> dict | None:
        rows = self._q("SELECT * FROM collections WHERE id=?", (cid,))
        if not rows:
            return None
        c = rows[0]
        c["builtin"] = bool(c["builtin"])
        c["documents"] = self._q("SELECT id, file_label AS label, pages FROM documents WHERE collection_id=? ORDER BY id",
                                 (cid,))
        return c

    def list_collections(self) -> list[dict]:
        rows = self._q(
            "SELECT c.id, c.name, c.builtin, c.status, c.error, "
            "(SELECT COUNT(*) FROM documents d WHERE d.collection_id=c.id) AS documents, "
            "(SELECT COUNT(*) FROM pages p WHERE p.collection_id=c.id) AS pages "
            "FROM collections c ORDER BY c.builtin DESC, c.created_at")
        for r in rows:
            r["builtin"] = bool(r["builtin"])
        return rows

    def set_collection_status(self, cid: str, status: str, version: str | None = None, error: str | None = None):
        self._x("UPDATE collections SET status=?, version=COALESCE(?, version), error=? WHERE id=?",
                (status, version, error, cid))

    def delete_collection(self, cid: str) -> None:
        with self.lock:
            for table, col in (("pages", "collection_id"), ("documents", "collection_id"), ("collections", "id")):
                self.db.execute(f"DELETE FROM {table} WHERE {col}=?", (cid,))

    def clear_collection_content(self, cid: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM pages WHERE collection_id=?", (cid,))
            self.db.execute("DELETE FROM documents WHERE collection_id=?", (cid,))

    # documents and pages
    def add_document(self, doc_id: str, cid: str, file_label: str, pdf_path: str, pages: int) -> None:
        self._x("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?)", (doc_id, cid, file_label, pdf_path, pages))

    def add_pages(self, cid: str, rows: list[tuple]) -> None:
        """rows: (page_id, document_id, page_no, label, text, image_path)."""
        with self.lock:
            self.db.execute("BEGIN")
            self.db.executemany("INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?,?)",
                                [(r[0], cid, *r[1:]) for r in rows])
            self.db.execute("COMMIT")

    def page_records(self, cid: str) -> list[PageRecord]:
        return [PageRecord(r["page_id"], r["label"], r["text"], r["image_path"]) for r in
                self._q("SELECT page_id, label, text, image_path FROM pages WHERE collection_id=? ORDER BY rowid",
                        (cid,))]

    def export_rows(self, cid: str) -> dict:
        """The document and page rows of a collection, in insert order (for a snapshot)."""
        return {
            "documents": self._q("SELECT id, file_label, pdf_path, pages FROM documents WHERE collection_id=? "
                                 "ORDER BY rowid", (cid,)),
            "pages": self._q("SELECT page_id, document_id, page_no, label, text, image_path FROM pages "
                             "WHERE collection_id=? ORDER BY rowid", (cid,)),
        }

    def page(self, page_id: str) -> dict | None:
        rows = self._q("SELECT p.*, d.pdf_path FROM pages p JOIN documents d ON d.id=p.document_id WHERE p.page_id=?",
                       (page_id,))
        return rows[0] if rows else None

    # jobs
    def create_job(self, kind: str, request: dict, status: str = "queued", result: dict | None = None,
                   limit: int | None = None) -> str | None:
        """With a limit, add the job only if fewer than `limit` jobs wait, and return None if not.
        The count and the insert hold the lock together, so parallel requests cannot pass the limit."""
        jid = new_id("j")
        now = time.time()
        with self.lock:
            if limit is not None:
                waiting = self.db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()[0]
                if waiting >= limit:
                    return None
            self.db.execute("INSERT INTO jobs (id, kind, status, request_json, result_json, created_at, finished_at) "
                            "VALUES (?,?,?,?,?,?,?)",
                            (jid, kind, status, json.dumps(request), json.dumps(result) if result is not None else None,
                             now, now if status == "done" else None))
        return jid

    def claim_next_job(self) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
            if not row:
                return None
            self.db.execute("UPDATE jobs SET status='running', started_at=? WHERE id=?", (time.time(), row["id"]))
        return self.get_job(row["id"])

    def update_job(self, jid: str, stage: str | None = None, done: int | None = None, total: int | None = None,
                   partial: dict | None = None) -> None:
        if partial is not None:
            self._x("UPDATE jobs SET partial_json=? WHERE id=?", (json.dumps(partial), jid))
        if stage is not None:
            self._x("UPDATE jobs SET stage=?, done=?, total=? WHERE id=?", (stage, done, total, jid))

    def finish_job(self, jid: str, result: dict | None = None, error: str | None = None) -> None:
        self._x("UPDATE jobs SET status=?, result_json=?, error=?, finished_at=?, stage=NULL, done=NULL, total=NULL "
                "WHERE id=?", ("failed" if error else "done", json.dumps(result) if result is not None else None,
                               error, time.time(), jid))

    def get_job(self, jid: str) -> dict | None:
        rows = self._q("SELECT * FROM jobs WHERE id=?", (jid,))
        if not rows:
            return None
        j = rows[0]
        for k in ("partial", "request", "result"):
            raw = j.pop(f"{k}_json")
            j[k] = json.loads(raw) if raw else None
        return j

    def queued_count(self) -> int:
        return self._q("SELECT COUNT(*) AS n FROM jobs WHERE status='queued'")[0]["n"]

    def queue_position(self, jid: str) -> int:
        return self._q("SELECT COUNT(*) AS n FROM jobs WHERE status='queued' AND rowid <= "
                       "(SELECT rowid FROM jobs WHERE id=?)", (jid,))[0]["n"]

    def active_job_for(self, kind: str, cid: str) -> bool:
        rows = self._q("SELECT request_json FROM jobs WHERE kind=? AND status IN ('queued','running')", (kind,))
        return any(json.loads(r["request_json"]).get("collection_id") == cid for r in rows)

    def active_job(self, cid: str) -> dict | None:
        """The queued or running ingest or restore job of a collection."""
        rows = self._q("SELECT id, request_json FROM jobs WHERE kind IN ('ingest','restore') "
                       "AND status IN ('queued','running') ORDER BY rowid")
        for r in rows:
            if json.loads(r["request_json"]).get("collection_id") == cid:
                return self.get_job(r["id"])
        return None

    def fail_running_jobs(self, reason: str) -> int:
        return self._x("UPDATE jobs SET status='failed', error=?, finished_at=? WHERE status='running'",
                       (reason, time.time()))
