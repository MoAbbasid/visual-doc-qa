"""Public HTTP routes. All /v1 routes need the X-API-Key header."""
import re
import secrets
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from vdqa import tracing
from vdqa.api.cache import cache_key
from vdqa.api.store import new_id
from vdqa.ingest.checks import MAX_BYTES, UploadError, check_pdf
from vdqa.pipeline.highlight import highlight_page
from vdqa.pipeline.index import collection_dir
from vdqa.pipeline.prompts import pipeline_version

RETRY_AFTER_S = "60"


def require_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    expected = request.app.state.settings.api_key
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key")


def clean_label(filename: str | None) -> str:
    name = re.split(r"[\\/]", filename or "")[-1]
    name = re.sub(r"[^A-Za-z0-9 ._()\-]", "", name)
    name = re.sub(r"\.{2,}", ".", name).strip()
    return (name or "document.pdf")[:100]


def queue_full(request: Request) -> bool:
    st = request.app.state
    return st.store.queued_count() >= st.settings.queue_limit


def too_busy() -> JSONResponse:
    return JSONResponse({"detail": "the queue is full, try again later"}, status_code=429,
                        headers={"Retry-After": RETRY_AFTER_S})


class QuestionIn(BaseModel):
    collection_id: str
    question: str = Field(max_length=1000)
    no_cache: bool = False

    @field_validator("question")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("the question is empty")
        return v.strip()


def job_view(store, job: dict) -> dict:
    return {
        "id": job["id"], "kind": job["kind"], "status": job["status"], "stage": job["stage"],
        "progress": {"done": job["done"], "total": job["total"]} if job["stage"] else None,
        "queue_position": store.queue_position(job["id"]) if job["status"] == "queued" else None,
        "partial": job["partial"], "result": job["result"], "error": job["error"], "created_at": job["created_at"],
    }


public = APIRouter()
v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])


@public.get("/healthz")
def healthz():
    return {"status": "ok"}


@public.get("/readyz")
def readyz(request: Request):
    h = request.app.state.models.health()
    return JSONResponse(h, status_code=200 if h.get("status") == "ready" else 503)


def job_brief(store, job: dict | None) -> dict | None:
    if job is None:
        return None
    return {"id": job["id"], "status": job["status"], "stage": job["stage"],
            "progress": {"done": job["done"], "total": job["total"]} if job["stage"] else None,
            "queue_position": store.queue_position(job["id"]) if job["status"] == "queued" else None}


@v1.get("/collections")
def list_collections(request: Request):
    """Each collection with its active ingest or restore job ("job"), so a client can show the loading progress."""
    store = request.app.state.store
    cols = store.list_collections()
    for c in cols:
        c["job"] = job_brief(store, store.active_job(c["id"])) if c["status"] != "ready" else None
    return cols


@v1.post("/collections", status_code=202)
def upload(request: Request, file: UploadFile = File(...), name: str = Form(..., min_length=1, max_length=80)):
    st = request.app.state
    data = file.file.read(MAX_BYTES + 1)
    try:
        check_pdf(data)
    except UploadError as e:
        raise HTTPException(e.status, e.message) from None
    if queue_full(request):  # cheap early answer; the job insert below makes the real check
        return too_busy()
    cid = new_id("c")
    cdir = collection_dir(st.settings.data_dir, cid)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "doc_000.pdf").write_bytes(data)
    st.store.create_collection(cid, name.strip(), False)
    jid = st.store.create_job("ingest", {"collection_id": cid, "file_label": clean_label(file.filename)},
                              limit=st.settings.queue_limit)
    if jid is None:  # the queue filled up since the early check
        st.store.delete_collection(cid)
        shutil.rmtree(cdir, ignore_errors=True)
        return too_busy()
    return {"collection_id": cid, "job_id": jid}


@v1.get("/collections/{cid}")
def get_collection(cid: str, request: Request):
    col = request.app.state.store.get_collection(cid)
    if col is None:
        raise HTTPException(404, "no such collection")
    return col


@v1.delete("/collections/{cid}", status_code=204)
def delete_collection(cid: str, request: Request):
    st = request.app.state
    col = st.store.get_collection(cid)
    if col is None:
        raise HTTPException(404, "no such collection")
    if col["builtin"]:
        raise HTTPException(403, "a built-in collection cannot be deleted")
    if st.store.active_job_for("ingest", cid):
        raise HTTPException(409, "the collection is being ingested")
    st.store.delete_collection(cid)
    shutil.rmtree(collection_dir(st.settings.data_dir, cid), ignore_errors=True)
    return Response(status_code=204)


@v1.post("/questions", status_code=202)
def ask(body: QuestionIn, request: Request):
    st = request.app.state
    col = st.store.get_collection(body.collection_id)
    if col is None:
        raise HTTPException(404, "no such collection")
    if col["status"] != "ready":
        raise HTTPException(409, f"the collection is {col['status']}")
    req = body.model_dump()
    if not body.no_cache:
        pv = pipeline_version()
        hit = st.cache.get(cache_key(col["version"] or col["id"], body.question, pv))
        if hit is not None:
            jid = st.store.create_job("question", req, status="done", result={**hit, "cached": True})
            tags = {"job_id": jid, "collection_id": col["id"], "pipeline_version": pv, "cache": "hit"}
            with tracing.trace("question", tags, {"question": body.question}) as t:
                t.output({k: hit.get(k) for k in ("answer", "short", "cited", "used")})
            return {"job_id": jid, "cached": True}
    jid = st.store.create_job("question", req, limit=st.settings.queue_limit)
    if jid is None:
        return too_busy()
    return {"job_id": jid, "cached": False}


@v1.get("/jobs/{jid}")
def get_job(jid: str, request: Request):
    store = request.app.state.store
    job = store.get_job(jid)
    if job is None:
        raise HTTPException(404, "no such job")
    return job_view(store, job)


@v1.get("/pages/{page_id}/image")
def page_image(page_id: str, request: Request, highlight: str | None = None):
    page = request.app.state.store.page(page_id)
    if page is None:
        raise HTTPException(404, "no such page")
    png = None
    if highlight and page["pdf_path"] and Path(page["pdf_path"]).exists():
        with tracing.trace("highlight", {"page_id": page_id}) as t:
            t0 = time.perf_counter()
            try:
                png = highlight_page(page["pdf_path"], page["page_no"], highlight)
            except Exception:
                png = None
            t.set(value=highlight, matched=png is not None, seconds=round(time.perf_counter() - t0, 3))
    if png is None:
        png = Path(page["image_path"]).read_bytes()
    return Response(png, media_type="image/png")
