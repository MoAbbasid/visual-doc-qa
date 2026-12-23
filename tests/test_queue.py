import threading
import time

import pytest
from conftest import _pdf_bytes
from fastapi.testclient import TestClient

from vdqa.api import routes
from vdqa.api.store import Store
from vdqa.clients.model import HttpModelClient
from vdqa.modelserver.app import create_app as create_model_app
from vdqa.modelserver.fake import FakeBackend, default_script


def test_create_job_respects_the_limit(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    assert s.create_job("question", {}, limit=2) and s.create_job("question", {}, limit=2)
    assert s.create_job("question", {}, limit=2) is None
    s.claim_next_job()  # a running job does not count as waiting
    assert s.create_job("question", {}, limit=2) is not None
    assert s.create_job("question", {}) is not None  # no limit: always added


def test_count_and_insert_happen_in_one_lock_hold(tmp_path):
    """The fix for parallel requests: count and insert run while the lock is held once.
    With two holds, a second request could count between them and also pass the limit."""
    s = Store(tmp_path / "db.sqlite")
    holds = []  # the SQL verbs run during each lock hold
    real_lock, real_db = s.lock, s.db

    class TracingLock:
        def __enter__(self):
            real_lock.acquire()
            holds.append([])

        def __exit__(self, *exc):
            real_lock.release()

    class TracingDb:
        def execute(self, sql, *args):
            holds[-1].append(sql.split()[0])
            return real_db.execute(sql, *args)

    s.lock, s.db = TracingLock(), TracingDb()
    s.create_job("question", {}, limit=5)
    assert holds == [["SELECT", "INSERT"]]


@pytest.fixture
def gated_api(tmp_path):
    """API with queue_limit=2 and a fake model whose generate() waits until the test opens the gate."""
    from vdqa.api.app import create_app
    from vdqa.config import Settings

    gate = threading.Event()

    def gated(prompt, images, max_new_tokens):
        gate.wait(10)
        return default_script(prompt, images, max_new_tokens)

    backend = FakeBackend(script=gated)
    backend.load()
    local = tmp_path / "builtin"
    (local / "sitreps").mkdir(parents=True)
    (local / "examples").mkdir(parents=True)
    (local / "sitreps" / "sitrep_092.pdf").write_bytes(_pdf_bytes(5))  # local files: no download
    (local / "examples" / "example.pdf").write_bytes(_pdf_bytes(2))
    settings = Settings(api_key="k", data_dir=tmp_path / "data", builtin_dir=local, queue_limit=2)
    with TestClient(create_model_app(backend)) as http, \
            TestClient(create_app(settings, HttpModelClient(http=http))) as c:
        c.headers["X-API-Key"] = "k"
        c.app.state.worker.poll_s = 0.01
        yield c, gate
        gate.set()


def _wait(client, path, ok, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(path).json()
        if ok(body):
            return body
        time.sleep(0.02)
    raise TimeoutError(path)


def test_full_queue_answers_429_with_retry_after(gated_api, monkeypatch):
    api, gate = gated_api
    _wait(api, "/v1/collections", lambda cols: all(c["status"] != "ingesting" for c in cols))

    def ask(i):
        return api.post("/v1/questions", json={"collection_id": "examples", "question": f"q{i}", "no_cache": True})

    first = ask(0).json()["job_id"]
    _wait(api, f"/v1/jobs/{first}", lambda j: j["status"] == "running")  # blocked in generate: not waiting
    second, third = ask(1), ask(2)
    assert second.status_code == 202 and third.status_code == 202  # 2 waiting = the limit
    full = ask(3)
    assert full.status_code == 429 and full.headers["Retry-After"] == "60"
    up = api.post("/v1/collections", files={"file": ("r.pdf", _pdf_bytes(1))}, data={"name": "r"})
    assert up.status_code == 429 and up.headers["Retry-After"] == "60"

    # the queue fills between the early check and the insert: the upload is undone, nothing is left behind
    monkeypatch.setattr(routes, "queue_full", lambda request: False)
    up = api.post("/v1/collections", files={"file": ("r.pdf", _pdf_bytes(1))}, data={"name": "r"})
    assert up.status_code == 429
    assert [c["id"] for c in api.get("/v1/collections").json()] == ["who-sitreps", "examples"]
    folders = api.app.state.settings.data_dir / "collections"
    assert sorted(d.name for d in folders.iterdir()) == ["examples", "who-sitreps"]

    gate.set()
    for jid in (first, second.json()["job_id"], third.json()["job_id"]):
        assert _wait(api, f"/v1/jobs/{jid}", lambda j: j["status"] in ("done", "failed"))["status"] == "done"
