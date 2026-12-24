"""Snapshots of the built-in collections: the first start saves them, a later start restores them with no model work."""
import json
import time
from contextlib import contextmanager

import httpx
import pytest
from conftest import make_builtin_dir, poll
from fastapi.testclient import TestClient

from vdqa.api import snapshots
from vdqa.api.app import create_app
from vdqa.api.snapshots import snapshot_label
from vdqa.config import Settings

PAGES = {"who-sitreps": 5, "examples": 2}


def local_pdfs(tmp_path):
    local = tmp_path / "builtin"
    return local if local.exists() else make_builtin_dir(local)


@contextmanager
def start(tmp_path, fake_models, data, **kw):
    """The app with a snapshot folder. It waits until all collections are ready and no job is queued or running."""
    kw.setdefault("builtin_dir", local_pdfs(tmp_path))
    settings = Settings(api_key="k", data_dir=tmp_path / data, snapshot_dir=tmp_path / "snap", **kw)
    with TestClient(create_app(settings, fake_models[1])) as c:
        c.headers["X-API-Key"] = "k"
        c.app.state.worker.poll_s = 0.01
        store, end = c.app.state.store, time.time() + 10
        while not all(store.get_collection(cid)["status"] == "ready" and store.active_job(cid) is None
                      for cid in PAGES):
            assert time.time() < end, store.list_collections()
            time.sleep(0.02)
        yield c


def meta(tmp_path, cid):
    return json.loads((tmp_path / "snap" / cid / "meta.json").read_text())


def test_first_start_saves_a_snapshot_of_each_builtin(tmp_path, fake_models):
    with start(tmp_path, fake_models, "data1"):
        pass
    for cid, pages in PAGES.items():
        m, folder = meta(tmp_path, cid), tmp_path / "snap" / cid
        assert m["label"] == snapshot_label() and m["pages"] == pages
        assert len(list((folder / "pages").glob("*.png"))) == pages
        assert (folder / "index.npz").exists()
        assert len(list((folder / "pdfs").glob("*.pdf"))) == m["documents"] == 1


def test_next_start_restores_with_no_model_work(tmp_path, fake_models):
    backend = fake_models[0]
    with start(tmp_path, fake_models, "data1") as c:
        version = c.app.state.store.get_collection("who-sitreps")["version"]
    backend.calls.clear()
    with start(tmp_path, fake_models, "data2") as c:
        assert "parse" not in backend.calls
        store = c.app.state.store
        assert store.get_collection("who-sitreps")["version"] == version
        assert {x["id"]: x["pages"] for x in c.get("/v1/collections").json()} == PAGES

        jid = c.post("/v1/questions", json={"collection_id": "who-sitreps", "question": "How many new cases?"}).json()
        job = poll(c, jid["job_id"])
        assert job["status"] == "done", job["error"]
        assert job["result"]["short"] == "37477"

        pid = store.page_records("who-sitreps")[0].page_id
        page = store.page(pid)
        assert page["image_path"].startswith(str(tmp_path / "data2"))
        assert page["pdf_path"].startswith(str(tmp_path / "data2"))
        for params in (None, {"highlight": "37,477"}):
            r = c.get(f"/v1/pages/{pid}/image", params=params)
            assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_restore_does_not_wait_for_the_model_service(tmp_path, fake_models):
    backend = fake_models[0]
    with start(tmp_path, fake_models, "data1"):
        pass
    backend.unavailable_next = 10**6  # the model service stays "starting"; a model wait would take model_wait_s
    try:
        with start(tmp_path, fake_models, "data2") as c:
            assert {x["status"] for x in c.get("/v1/collections").json()} == {"ready"}
    finally:
        backend.unavailable_next = 0


@pytest.mark.parametrize("why", ["label", "switch", "no-meta", "broken"])
def test_rebuild_ingests_again_with_the_saved_pdfs(tmp_path, fake_models, monkeypatch, why):
    backend = fake_models[0]
    with start(tmp_path, fake_models, "data1"):
        pass
    kw = {}
    if why == "label":
        monkeypatch.setattr(snapshots, "snapshot_label", lambda: "new")
    elif why == "switch":
        kw["rebuild_builtins"] = True
    else:  # "no-meta": the save stopped before its end; "broken": a restore fails, so the worker ingests instead
        for cid in PAGES:
            (tmp_path / "snap" / cid / ("meta.json" if why == "no-meta" else "records.json")).unlink()

    def offline(*a, **k):
        raise httpx.ConnectError("no network in this test")

    monkeypatch.setattr(httpx, "get", offline)
    backend.calls.clear()
    with start(tmp_path, fake_models, "data2", builtin_dir=None, **kw) as c:
        assert "parse" in backend.calls
        assert {x["id"]: x["pages"] for x in c.get("/v1/collections").json()} == PAGES
    for cid in PAGES:
        assert meta(tmp_path, cid)["label"] == snapshots.snapshot_label()


def test_a_half_copied_pdf_folder_is_not_seeded(tmp_path, fake_models):
    """A save that stopped during the PDF copy leaves a missing or short PDF. A rebuild must not use such a folder."""
    with start(tmp_path, fake_models, "data1"):
        pass
    snap = tmp_path / "snap"
    assert snapshots.seed_pdfs(snap, "who-sitreps", tmp_path / "ok") == 1
    pdf = next((snap / "who-sitreps" / "pdfs").glob("*.pdf"))
    pdf.write_bytes(pdf.read_bytes()[:100])  # cut short
    assert snapshots.seed_pdfs(snap, "who-sitreps", tmp_path / "short") == 0
    next((snap / "examples" / "pdfs").glob("*.pdf")).unlink()  # missing
    assert snapshots.seed_pdfs(snap, "examples", tmp_path / "missing") == 0
    assert not (tmp_path / "short").exists() and not (tmp_path / "missing").exists()


@pytest.mark.parametrize("damage", ["short-index", "records-mismatch"])
def test_a_damaged_snapshot_is_not_restored(tmp_path, fake_models, damage):
    backend = fake_models[0]
    with start(tmp_path, fake_models, "data1"):
        pass
    folder = tmp_path / "snap" / "who-sitreps"
    if damage == "short-index":
        (folder / "index.npz").write_bytes((folder / "index.npz").read_bytes()[:200])
    else:
        records = json.loads((folder / "records.json").read_text())
        records["pages"] = records["pages"][:-1]
        (folder / "records.json").write_text(json.dumps(records))
    backend.calls.clear()
    with start(tmp_path, fake_models, "data2") as c:
        assert "parse" in backend.calls  # it ingested again in place of a broken restore
        assert {x["id"]: x["pages"] for x in c.get("/v1/collections").json()} == PAGES
