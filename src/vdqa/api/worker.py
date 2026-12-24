"""One worker thread runs one job at a time, because the GPU runs one model call at a time."""
import logging
import threading
import time

from vdqa import tracing
from vdqa.api import snapshots
from vdqa.api.cache import AnswerCache, cache_key
from vdqa.api.store import Store
from vdqa.clients.model import HttpModelClient, ModelUnavailable
from vdqa.config import Settings
from vdqa.ingest import builtins
from vdqa.ingest.run import DocSpec, ingest
from vdqa.pipeline import qa
from vdqa.pipeline.corpus import Corpus
from vdqa.pipeline.index import PageIndex, collection_dir, index_path
from vdqa.pipeline.prompts import pipeline_version

log = logging.getLogger("vdqa.worker")


class JobError(Exception):
    """A job failed for a known reason. The message goes to the client."""


class StoreProgress:
    def __init__(self, store: Store, jid: str):
        self.store, self.jid, self.parts = store, jid, {}

    def stage(self, name: str, done: int | None = None, total: int | None = None) -> None:
        self.store.update_job(self.jid, stage=name, done=done, total=total)

    def partial(self, key: str, value: object) -> None:
        self.parts[key] = value
        self.store.update_job(self.jid, partial=self.parts)


class JobWorker(threading.Thread):
    def __init__(self, store: Store, cache: AnswerCache, models: HttpModelClient, settings: Settings,
                 poll_s: float = 0.5, model_poll_s: float = 5.0):
        super().__init__(daemon=True, name="vdqa-worker")
        self.store, self.cache, self.models, self.settings = store, cache, models, settings
        self.poll_s, self.model_poll_s = poll_s, model_poll_s
        self.halt = threading.Event()
        self.indexes: dict[tuple[str, str], PageIndex] = {}
        self.handlers = {"question": self.run_question, "ingest": self.run_ingest, "restore": self.run_restore}

    def stop(self) -> None:
        self.halt.set()

    def run(self) -> None:
        while not self.halt.is_set():
            job = self.store.claim_next_job()
            if job is None:
                self.halt.wait(self.poll_s)
                continue
            self.run_job(job)

    def run_job(self, job: dict) -> None:
        progress = StoreProgress(self.store, job["id"])
        for attempt in (1, 2):
            try:
                if job["kind"] != "restore" and not self.wait_for_model(progress):  # a restore needs no model
                    raise ModelUnavailable("not ready")
                result = self.handlers[job["kind"]](job, progress)
                self.store.finish_job(job["id"], result=result)
                return
            except ModelUnavailable as e:
                log.warning("job %s: model service unavailable (%s), attempt %d", job["id"], e, attempt)
                if attempt == 2:
                    self.on_failed(job, "model service not ready")
            except JobError as e:
                self.on_failed(job, str(e))
                return
            except Exception as e:  # the job fails, the worker goes on
                log.exception("job %s failed", job["id"])
                self.on_failed(job, f"{type(e).__name__}: {e}")
                return

    def on_failed(self, job: dict, error: str) -> None:
        self.store.finish_job(job["id"], error=error)
        cid = job["request"].get("collection_id")
        if job["kind"] == "ingest" and self.store.get_collection(cid):
            self.store.set_collection_status(cid, "failed", error=error)

    def wait_for_model(self, progress: StoreProgress) -> bool:
        if self.models.is_ready():
            return True
        progress.stage("waiting_for_model")
        deadline = time.monotonic() + self.settings.model_wait_s
        while time.monotonic() < deadline and not self.halt.is_set():
            self.halt.wait(self.model_poll_s)
            if self.models.is_ready():
                return True
        return False

    def index(self, col: dict) -> PageIndex:
        key = (col["id"], col["version"] or "")
        if key not in self.indexes:
            self.indexes[key] = PageIndex.load(index_path(self.settings.data_dir, col["id"]))
        return self.indexes[key]

    def run_question(self, job: dict, progress: StoreProgress) -> dict:
        req = job["request"]
        col = self.store.get_collection(req["collection_id"])
        if col is None:
            raise JobError("collection deleted")
        if col["status"] != "ready":
            raise JobError(f"collection is {col['status']}")
        corpus = Corpus(self.store.page_records(col["id"]))
        pv = pipeline_version()
        tags = {"job_id": job["id"], "collection_id": col["id"], "pipeline_version": pv, "cache": "miss",
                "model_url": self.settings.model_url}
        with tracing.trace("question", tags, {"question": req["question"]}) as t:
            res = qa.answer(self.models, self.index(col), corpus, req["question"], progress)
            t.output({k: res[k] for k in ("answer", "short", "cited", "used")})
        res.update(labels={p: corpus.label(p) for p in res["retrieved"]}, collection_id=col["id"], cached=False,
                   pipeline_version=pv)
        if not req.get("no_cache"):
            self.cache.put(cache_key(col["version"] or col["id"], req["question"], pv), res)
        return res

    def run_ingest(self, job: dict, progress: StoreProgress) -> dict:
        req = job["request"]
        cid = req["collection_id"]
        col = self.store.get_collection(cid)
        if col is None:
            raise JobError("collection deleted")
        self.store.set_collection_status(cid, "ingesting")
        cdir = collection_dir(self.settings.data_dir, cid)
        local = self.settings.builtin_dir
        seed = self.settings.data_dir / "seed-pdfs"
        if col["builtin"] and local is None and snapshots.seed_pdfs(self.settings.snapshot_dir, cid,
                                                                     seed / builtins.LOCAL_SUBDIRS[cid]):
            local = seed  # a rebuild uses the saved PDFs and downloads nothing
        if cid == "who-sitreps":
            docs = builtins.sitrep_docs(cdir / "pdfs", local, progress=progress)
        elif cid == "examples":
            docs = builtins.example_docs(cdir / "pdfs", local, progress=progress)
        else:
            docs = [DocSpec(cdir / "doc_000.pdf", cid, req["file_label"])]
        if not docs:
            raise JobError("no PDFs: download failed and no local files")
        with tracing.trace("ingest", {"job_id": job["id"], "collection_id": cid}) as t:
            result = ingest(self.models, self.store, cid, docs, self.settings.data_dir, progress)
            t.output(result)
        version = builtins.content_version(docs) if col["builtin"] else cid
        self.store.set_collection_status(cid, "ready", version=version)
        if col["builtin"] and self.settings.snapshot_dir:
            try:
                result["saved_pages"] = snapshots.save(self.store, self.settings.data_dir, self.settings.snapshot_dir, cid)
            except Exception:  # the collection works; the next start ingests again
                log.exception("snapshot not saved: %s", cid)
        return result

    def run_restore(self, job: dict, progress: StoreProgress) -> dict:
        cid = job["request"]["collection_id"]
        try:
            return snapshots.restore(self.store, self.settings.data_dir, self.settings.snapshot_dir, cid, progress)
        except Exception as e:  # a broken snapshot: ingest again, which also saves a new snapshot
            log.exception("snapshot not restored: %s; ingesting again", cid)
            self.store.create_job("ingest", {"collection_id": cid})
            return {"collection_id": cid, "restored": False, "error": f"{type(e).__name__}: {e}"}
