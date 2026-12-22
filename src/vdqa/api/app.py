"""The API service app: routes, SQLite store, answer cache and the job worker."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from vdqa import __version__
from vdqa.api.cache import SqliteAnswerCache
from vdqa.api.routes import public, v1
from vdqa.api.store import Store
from vdqa.api.worker import JobWorker
from vdqa.clients.model import HttpModelClient
from vdqa.config import Settings
from vdqa.ingest.builtins import BUILTINS

log = logging.getLogger("vdqa.api")


def create_app(settings: Settings | None = None, models: HttpModelClient | None = None,
               start_worker: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    if not settings.api_key:
        raise RuntimeError("VDQA_API_KEY is not set")
    models = models or HttpModelClient(settings.model_url, settings.model_timeout_s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = settings.data_dir / "vdqa.sqlite"
        store = Store(db)
        n = store.fail_running_jobs("service restarted")
        if n:
            log.warning("%d running job(s) failed because the service restarted", n)
        for cid, name in BUILTINS.items():
            col = store.get_collection(cid)
            if col is None:
                store.create_collection(cid, name, True)
            if (col is None or col["status"] != "ready") and not store.active_job_for("ingest", cid):
                store.create_job("ingest", {"collection_id": cid})
        worker = JobWorker(store, SqliteAnswerCache(db), models, settings)
        app.state.settings, app.state.store, app.state.cache = settings, store, worker.cache
        app.state.models, app.state.worker = models, worker
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="Visual document QA", version=__version__, lifespan=lifespan)
    app.include_router(public)
    app.include_router(v1)
    return app
