"""The API service app: routes, SQLite store, answer cache and the job worker."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from vdqa import __version__, tracing
from vdqa.api import snapshots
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
        tracing.configure()
        db = settings.data_dir / "vdqa.sqlite"
        store = Store(db)
        n = store.fail_running_jobs("service restarted")
        if n:
            log.warning("%d running job(s) failed because the service restarted", n)
        for cid, name in BUILTINS.items():
            col = store.get_collection(cid)
            if col is None:
                store.create_collection(cid, name, True)
            if (col is None or col["status"] != "ready") and store.active_job(cid) is None:
                restore = snapshots.usable(settings.snapshot_dir, cid, settings.rebuild_builtins)
                store.create_job("restore" if restore else "ingest", {"collection_id": cid})
        worker = JobWorker(store, SqliteAnswerCache(db), models, settings)
        app.state.settings, app.state.store, app.state.cache = settings, store, worker.cache
        app.state.models, app.state.worker = models, worker
        if start_worker:
            worker.start()
        yield
        worker.stop()
        tracing.flush()

    app = FastAPI(title="Visual document QA", version=__version__, lifespan=lifespan)
    app.include_router(public)
    app.include_router(v1)
    if _mount_ui(app, settings):
        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/ui/?__theme=light")  # the login page is light too
    return app


def _mount_ui(app: FastAPI, settings: Settings) -> bool:
    if not settings.ui_password:
        log.warning("no /ui: set VDQA_UI_PASSWORD to turn on the UI")
        return False
    try:
        from vdqa.ui.app import mount_ui
    except ImportError as e:
        log.warning("no /ui: %s (install the ui extra)", e)
        return False
    mount_ui(app, settings)
    return True
