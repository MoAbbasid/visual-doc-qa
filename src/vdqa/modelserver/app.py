"""The model service: model calls only, no state. One app, two backends (real and fake)."""
import logging
import threading
from contextlib import asynccontextmanager
from typing import Protocol

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from vdqa.wire import b64d, encode_array

log = logging.getLogger("vdqa.model")
MAX_IMAGES_PER_CALL = 8


class OutOfMemory(Exception):
    """The GPU ran out of memory for this call."""


class Backend(Protocol):
    ready: bool

    def load(self) -> None: ...
    def info(self) -> dict: ...
    def parse(self, pdf: bytes, n_pages: int) -> list[str]: ...
    def embed_page(self, png: bytes) -> np.ndarray: ...
    def embed_question(self, text: str) -> np.ndarray: ...
    def generate(self, prompt: str, images: list[bytes], max_new_tokens: int) -> tuple[str, int, float, int]: ...


class EmbedPagesIn(BaseModel):
    images: list[str] = Field(max_length=MAX_IMAGES_PER_CALL)


class EmbedQuestionIn(BaseModel):
    text: str


class GenerateIn(BaseModel):
    prompt: str
    images: list[str] = []
    max_new_tokens: int = Field(gt=0, le=1024)


def create_app(backend: Backend) -> FastAPI:
    lock = threading.Lock()
    state = {"error": None}

    def load():
        try:
            backend.load()
            log.info("models loaded")
        except Exception as e:  # keep the service up so /health can report the error
            state["error"] = repr(e)
            log.exception("model load failed")

    @asynccontextmanager
    async def lifespan(app):
        threading.Thread(target=load, daemon=True).start()
        yield

    app = FastAPI(title="vdqa model service", lifespan=lifespan)

    def call(fn, *args):
        if not backend.ready:
            return JSONResponse({"error": "loading", "detail": state["error"]}, status_code=503)
        with lock:
            try:
                return fn(*args)
            except OutOfMemory:
                return JSONResponse({"error": "oom"}, status_code=507)

    @app.get("/health")
    def health():
        ready = backend.ready
        status = "ready" if ready else ("failed" if state["error"] else "loading")
        return {"status": status, "error": state["error"], **(backend.info() if ready else {})}

    @app.post("/parse")
    def parse(file: UploadFile = File(...), n_pages: int = Form(...)):
        pdf = file.file.read()
        out = call(backend.parse, pdf, n_pages)
        return out if isinstance(out, JSONResponse) else {"pages": out}

    @app.post("/embed/pages")
    def embed_pages(body: EmbedPagesIn):
        def run():
            return [encode_array(backend.embed_page(b64d(s))) for s in body.images]
        out = call(run)
        return out if isinstance(out, JSONResponse) else {"embeddings": out}

    @app.post("/embed/question")
    def embed_question(body: EmbedQuestionIn):
        out = call(backend.embed_question, body.text)
        return out if isinstance(out, JSONResponse) else {"embedding": encode_array(out)}

    @app.post("/generate")
    def generate(body: GenerateIn):
        out = call(backend.generate, body.prompt, [b64d(s) for s in body.images], body.max_new_tokens)
        if isinstance(out, JSONResponse):
            return out
        text, n_in, seconds, n_out = out
        return {"text": text, "input_tokens": n_in, "seconds": seconds, "output_tokens": n_out}

    return app
