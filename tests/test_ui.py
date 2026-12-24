"""The UI handlers run through the real API routes with fake models. Login and mount go through HTTP."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import _pdf_bytes, make_builtin_dir
from fastapi.testclient import TestClient
from PIL import Image

from vdqa.api.app import create_app
from vdqa.config import Settings
from vdqa.modelserver.fake import default_script
from vdqa.ui.app import LOADING_TEXT, ask_flow, refresh_view, stage_text, upload_flow
from vdqa.ui.client import ApiClient

SITREP_LABEL = "WHO Malaysia COVID-19 Situation Report 92"
EXAMPLES = "Example reports (World Bank, DOSM)"
KEY = {"X-API-Key": "k"}


@pytest.fixture
def ui(tmp_path, fake_models):
    backend, models = fake_models
    settings = Settings(api_key="k", ui_password="pw", data_dir=tmp_path / "data",
                        builtin_dir=make_builtin_dir(tmp_path / "builtin"))
    with TestClient(create_app(settings, models)) as c:
        c.app.state.worker.poll_s = 0.01
        api = ApiClient("http://testserver", "k", http=c)
        end = time.time() + 20
        while {x["status"] for x in api.collections()} != {"ready"}:
            assert time.time() < end, api.collections()
            time.sleep(0.05)
        yield SimpleNamespace(client=c, api=api, backend=backend)


def last(flow):
    return list(flow)[-1]


def red_pixels(img: Image.Image) -> int:
    """The highlight box has a red outline; a plain page has no red."""
    a = np.asarray(img.convert("RGB")).astype(int)
    return int(((a[..., 0] > 200) & (a[..., 1] < 80) & (a[..., 2] < 80)).sum())


def not_found_script(prompt, images, max_new_tokens):
    if "unicorn" in prompt and prompt.startswith("Answer the question using only the notes"):
        return '{"answer": "NOT_FOUND", "short": "", "pages": []}'
    if "unicorn" in prompt:
        return "NONE"
    return default_script(prompt, images, max_new_tokens)


def test_stage_text():
    assert stage_text({"status": "queued", "queue_position": 2}) == "Queued: place 2"
    run = {"status": "running"}
    assert stage_text({**run, "stage": "waiting_for_model", "progress": None}) == "The models are loading"
    assert stage_text({**run, "stage": "restoring", "progress": {"done": 3, "total": 155}}) == \
        "Loading saved page 3 of 155"
    assert stage_text({**run, "stage": "retrieving", "progress": None}) == "Finding pages"
    assert stage_text({**run, "stage": "reading", "progress": {"done": 3, "total": 5}}) == "Reading page 3 of 5"
    assert stage_text({**run, "stage": "rereading_images", "progress": {"done": 2, "total": 5}}) == \
        "Reading the pages again as images, page 2 of 5"
    assert stage_text({**run, "stage": "embedding", "progress": {"done": 8, "total": 12}}) == "Embedding page 8 of 12"
    assert stage_text({**run, "stage": "new_stage", "progress": None}) == "new_stage"
    assert stage_text({"status": "failed", "error": "collection deleted"}) == "Failed: collection deleted"


def test_ask_shows_answer_source_notes_and_highlighted_page(ui):
    v = last(ask_flow(ui.api, "How many cases?", "who-sitreps", poll_s=0.01))
    assert v.status == "Done" and v.answer == "37,477 new cases."
    assert SITREP_LABEL in v.source
    assert "read as text" in v.info and "from cache" not in v.info
    img, label = v.pages[0]
    assert isinstance(img, Image.Image) and label in v.source
    assert red_pixels(img) > 50
    assert "Value 37,477" in v.checked
    again = last(ask_flow(ui.api, "how many  cases?", "who-sitreps", poll_s=0.01))
    assert "from cache" in again.info and again.answer == v.answer


def test_not_found_shows_the_closest_pages(ui):
    ui.backend.script = not_found_script
    v = last(ask_flow(ui.api, "How many unicorns?", "who-sitreps", poll_s=0.01))
    assert v.answer == "Not found in these documents."
    assert v.source.startswith("Closest pages checked: ") and len(v.pages) == 2
    assert "read as image" in v.info
    assert red_pixels(v.pages[0][0]) == 0


def test_ask_errors_are_shown_as_text(ui):
    assert last(ask_flow(ui.api, "  ", "who-sitreps")).status == "Type a question."
    assert last(ask_flow(ui.api, "How many?", None)).status == "Pick a collection."
    assert last(ask_flow(ui.api, "How many?", "c_nope")).status == "Error: no such collection"
    assert "1000 characters" in last(ask_flow(ui.api, "x" * 1001, "who-sitreps")).status
    ui.client.app.state.settings.queue_limit = 0
    assert last(ask_flow(ui.api, "How many?", "who-sitreps")).status == "The queue is full. Try again in 60 s."


def test_upload_then_ask(ui, tmp_path):
    pdf = tmp_path / "My report.pdf"
    pdf.write_bytes(_pdf_bytes(3))
    v = last(upload_flow(ui.api, str(pdf), "", poll_s=0.01))
    assert v.status == "Ready: My report (3 pages)"
    cid = v.collection["value"]
    assert cid.startswith("c_") and ("My report (3 pages)", cid) in v.collection["choices"]
    assert last(ask_flow(ui.api, "How many cases?", cid, poll_s=0.01)).answer == "37,477 new cases."


def test_bad_upload_shows_the_api_message(ui, tmp_path):
    bad = tmp_path / "notes.pdf"
    bad.write_text("hello")
    assert last(upload_flow(ui.api, str(bad), "notes", poll_s=0.01)).status == "Upload failed: the file is not a PDF"
    assert last(upload_flow(ui.api, None, "x")).status == "Choose a PDF file first."
    assert len(ui.api.collections()) == 2


def examples_loading(ui):
    """The examples collection looks like an ingest at page 40 of 155. The worker is stopped, so nothing moves."""
    worker, store = ui.client.app.state.worker, ui.client.app.state.store
    worker.stop()
    worker.join(5)
    store.set_collection_status("examples", "ingesting")
    jid = store.create_job("ingest", {"collection_id": "examples"})
    assert store.claim_next_job()["id"] == jid
    store.update_job(jid, stage="embedding", done=40, total=155)


def test_status_shows_progress_and_greys_out_ask_for_a_loading_collection(ui):
    examples_loading(ui)
    v = refresh_view(ui.api, "examples")
    assert f"{EXAMPLES}: Embedding page 40 of 155" in v.status
    assert '<progress value="40" max="155">' in v.status and "vdqa-spin" in v.status
    assert v.ask["interactive"] is False and v.timer["active"] is True
    assert (f"{EXAMPLES} (loading)", "examples") in v.collection["choices"]
    assert "value" not in v.collection  # a refresh never sets the value back: the user may have picked another one
    assert refresh_view(ui.api, "who-sitreps").ask["interactive"] is True
    cols = {c["id"]: c for c in ui.client.get("/v1/collections", headers=KEY).json()}
    assert cols["examples"]["job"]["progress"] == {"done": 40, "total": 155}
    assert cols["who-sitreps"]["job"] is None


def test_first_load_fills_the_documents_table_and_the_timer_stops(ui):
    v = refresh_view(ui.api, None)
    assert v.collection["value"] == "who-sitreps"  # only at the first load, or when the collection is gone
    assert refresh_view(ui.api, "c_gone").collection["value"] == "who-sitreps"
    assert ("WHO Malaysia COVID-19 situation reports (5 pages)", "who-sitreps") in v.collection["choices"]
    assert v.docs == [[SITREP_LABEL, 5]] and v.docs_box["label"] == "Documents in this collection: 1 document, 5 pages"
    assert v.status == "" and v.timer["active"] is False and v.ask["interactive"] is True


def test_failed_collection_shows_its_error_and_the_timer_stops(ui):
    ui.client.app.state.store.set_collection_status("examples", "failed", error="no PDFs")
    v = refresh_view(ui.api, "examples")
    assert f"{EXAMPLES}: failed (no PDFs)" in v.status and "vdqa-spin" not in v.status
    assert (f"{EXAMPLES} (failed)", "examples") in v.collection["choices"]
    assert v.ask["interactive"] is False and v.timer["active"] is False


def test_ask_on_a_loading_collection_shows_a_friendly_line(ui):
    examples_loading(ui)
    assert last(ask_flow(ui.api, "What GDP growth?", "examples")).status == LOADING_TEXT


def test_ui_needs_its_own_login_and_api_still_needs_the_key(ui):
    c = ui.client
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/?__theme=light"
    assert c.get("/ui/gradio_api/info").status_code == 401
    assert c.post("/ui/login", data={"username": "vdqa", "password": "wrong"}).status_code == 400
    assert c.post("/ui/login", data={"username": "other", "password": "pw"}).status_code == 400
    assert c.post("/ui/login", data={"username": "vdqa", "password": "pw"}).status_code == 200
    assert c.get("/ui/gradio_api/info").status_code == 200
    assert c.get("/v1/collections").status_code == 401
    assert c.get("/v1/collections", headers={"X-API-Key": "k"}).status_code == 200


def test_no_password_means_no_ui(tmp_path, fake_models):
    settings = Settings(api_key="k", data_dir=tmp_path / "data", builtin_dir=make_builtin_dir(tmp_path / "b"))
    with TestClient(create_app(settings, fake_models[1])) as c:
        assert c.get("/ui/").status_code == 404
        assert c.get("/", follow_redirects=False).status_code == 404
        assert c.get("/healthz").status_code == 200
