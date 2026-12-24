import pytest
from fastapi.testclient import TestClient

from vdqa.clients.model import HttpModelClient
from vdqa.modelserver.app import create_app
from vdqa.modelserver.fake import FakeBackend


@pytest.fixture
def fake_models():
    backend = FakeBackend()
    backend.load()
    with TestClient(create_app(backend)) as http:
        yield backend, HttpModelClient(http=http)


def not_found_script(prompt, images, n):
    return "NONE" if prompt.startswith("You are reading") else '{"answer": "NOT_FOUND", "short": "NOT_FOUND", "pages": []}'


class RecordingClient:
    """Stands in for the Weave client and keeps every call that vdqa.tracing makes."""

    def __init__(self):
        self.calls = []

    def create_call(self, op, inputs, parent=None, attributes=None, display_name=None, *, use_stack=True):
        from types import SimpleNamespace

        call = SimpleNamespace(op=op, inputs=inputs, parent=parent, attributes=dict(attributes or {}), summary={},
                               output=None, exception=None)
        self.calls.append(call)
        return call

    def finish_call(self, call, output=None, exception=None):
        call.output, call.exception = output, exception

    def flush(self):
        pass

    @property
    def roots(self):
        return [(c.op, c.attributes) for c in self.calls if c.parent is None]

    @property
    def spans(self):
        """(name, attributes and summary) of every call under the last root, in order."""
        root = [c for c in self.calls if c.parent is None][-1]

        def under(c):
            while c.parent is not None:
                if c.parent is root:
                    return True
                c = c.parent
            return False

        return [(c.op, {**c.attributes, **c.summary}) for c in self.calls if under(c)]


@pytest.fixture
def recorder():
    from vdqa import tracing

    client = RecordingClient()
    tracing.set_client(client)
    yield client
    tracing.reset()


class RecordingProgress:
    def __init__(self):
        self.stages, self.partials = [], {}

    def stage(self, name, done=None, total=None):
        self.stages.append(name)

    def partial(self, key, value):
        self.partials[key] = value


@pytest.fixture
def sitrep_corpus(tmp_path, fake_models):
    from types import SimpleNamespace

    from PIL import Image

    from vdqa.pipeline.corpus import Corpus, PageRecord
    from vdqa.pipeline.index import PageIndex, save_index

    _, client = fake_models
    pages = []
    for i in range(1, 7):
        img = tmp_path / f"p{i}.png"
        Image.new("RGB", (600, 800), (255, 255 - i * 20, 255)).save(img)
        pages.append(PageRecord(f"sit:092:{i}", f"Report 92 (page {i})", f"page {i} " + "x" * 6000, str(img)))
    embs = client.embed_pages([open(p.image_path, "rb").read() for p in pages])
    save_index(tmp_path / "index.npz", [p.page_id for p in pages], embs)
    return SimpleNamespace(corpus=Corpus(pages), index=PageIndex.load(tmp_path / "index.npz"))


@pytest.fixture
def worker_env(tmp_path, fake_models, sitrep_corpus):
    import shutil
    import time
    from types import SimpleNamespace

    from vdqa.api.cache import SqliteAnswerCache
    from vdqa.api.store import Store
    from vdqa.api.worker import JobWorker
    from vdqa.config import Settings
    from vdqa.pipeline.index import index_path

    backend, client = fake_models
    settings = Settings(api_key="k", data_dir=tmp_path / "data", model_wait_s=5)
    store = Store(settings.data_dir / "vdqa.sqlite")
    cid = "c_test"
    store.create_collection(cid, "test", False)
    store.add_document(f"{cid}:doc", cid, "report.pdf", "", 6)
    pages = list(sitrep_corpus.corpus.pages.values())
    store.add_pages(cid, [(p.page_id, f"{cid}:doc", i + 1, p.label, p.text, p.image_path) for i, p in enumerate(pages)])
    index_path(settings.data_dir, cid).parent.mkdir(parents=True)
    shutil.copy(tmp_path / "index.npz", index_path(settings.data_dir, cid))
    store.set_collection_status(cid, "ready", version="v1")

    stages: dict[str, list[str]] = {}
    update = store.update_job

    def recording_update(jid, stage=None, **kw):
        if stage:
            stages.setdefault(jid, []).append(stage)
        update(jid, stage=stage, **kw)

    store.update_job = recording_update
    worker = JobWorker(store, SqliteAnswerCache(settings.data_dir / "vdqa.sqlite"), client, settings,
                       poll_s=0.01, model_poll_s=0.01)

    def ask(q):
        return store.create_job("question", {"collection_id": cid, "question": q, "no_cache": False})

    def wait(jid, timeout=10):
        end = time.time() + timeout
        while time.time() < end:
            job = store.get_job(jid)
            if job["status"] in ("done", "failed"):
                return job
            time.sleep(0.02)
        raise TimeoutError(jid)

    worker.start()
    yield SimpleNamespace(backend=backend, store=store, cid=cid, worker=worker, ask=ask, wait=wait,
                          seen_stages=lambda jid: stages.get(jid, []))
    worker.stop()


def _pdf_bytes(n, text="Total 37,477 cases"):
    import pymupdf

    doc = pymupdf.open()
    for i in range(n):
        doc.new_page().insert_text((72, 72), f"{text} for the week ending 27 November 2022 (page {i + 1})")
    return doc.tobytes()


def make_builtin_dir(local):
    """Small local PDFs for the two built-in collections, so no test downloads anything."""
    (local / "sitreps").mkdir(parents=True)
    (local / "examples").mkdir(parents=True)
    (local / "sitreps" / "sitrep_092.pdf").write_bytes(_pdf_bytes(5))
    (local / "examples" / "example.pdf").write_bytes(_pdf_bytes(2, "GDP growth 4.5"))
    return local


@pytest.fixture
def make_pdf():
    return _pdf_bytes


@pytest.fixture
def api(tmp_path, fake_models):
    from vdqa.api.app import create_app
    from vdqa.config import Settings

    settings = Settings(api_key="k", data_dir=tmp_path / "data", builtin_dir=make_builtin_dir(tmp_path / "builtin"))
    _, models = fake_models
    with TestClient(create_app(settings, models)) as c:
        c.headers["X-API-Key"] = "k"
        c.app.state.worker.poll_s = 0.01
        yield c


def poll(client, jid, timeout=20):
    import time

    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/v1/jobs/{jid}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError(jid)
