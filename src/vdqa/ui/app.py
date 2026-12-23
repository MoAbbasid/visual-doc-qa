"""Gradio UI at /ui. It is one client of the public API: every call goes over HTTP with the API key.
The handlers are plain `def` generators. Gradio runs them in its thread pool, so a call from a handler
to the API in the same process cannot block the server's event loop."""
import io
import secrets
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import gradio as gr
from fastapi import FastAPI
from PIL import Image

from vdqa.config import Settings
from vdqa.ui.client import ApiClient, ApiError

USER = "vdqa"
POLL_S = 1.0
MAX_WAIT_S = 20 * 60

STAGES = {
    "waiting_for_model": "The model service is starting (about 1 min)",
    "downloading": "Downloading file",
    "retrieving": "Finding pages",
    "reading": "Reading page",
    "combining": "Writing the answer",
    "rereading_images": "Reading the pages again as images, page",
    "rendering": "Rendering page",
    "parsing": "Parsing document",
    "embedding": "Embedding page",
}
COUNTED = {"downloading", "reading", "rereading_images", "rendering", "parsing", "embedding"}

SITREPS = "who-sitreps"
START_CHOICES = [("WHO Malaysia COVID-19 situation reports", SITREPS), ("Example reports", "examples")]  # load() updates
EXAMPLES = [
    ["How many confirmed COVID-19 cases had Malaysia reported in total by the week ending 1 May 2022?", SITREPS],
    ["What was the positivity rate in FT Kuala Lumpur for the week ending 25 December 2022?", SITREPS],
    ["How many vaccine doses had been administered in total by the week ending 7 August 2022?", SITREPS],
    ["What share of Kedah's population had received 2 doses in the week ending 15 May 2022?", SITREPS],
    ["What was the COVID-19 ICU bed occupancy rate in FT Putrajaya for the week ending 7 November 2021?", SITREPS],
    ["According to the World Bank, what was Malaysia's fiscal deficit in 2024?", "examples"],
    ["What GDP growth does the World Bank expect for Malaysia in 2025?", "examples"],
]

HEADER = """
<div style="display:flex;align-items:center;gap:14px;padding:6px 0 4px">
  <svg width="46" height="46" viewBox="0 0 48 48" aria-hidden="true">
    <rect x="7" y="4" width="26" height="34" rx="3" fill="#ccfbf1" stroke="#0f766e" stroke-width="2.5"/>
    <path d="M13 13h14M13 19h14M13 25h8" stroke="#0f766e" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="32" cy="32" r="8" fill="#ffffff" stroke="#0d9488" stroke-width="3"/>
    <path d="M38 38l6 6" stroke="#0d9488" stroke-width="3.5" stroke-linecap="round"/>
  </svg>
  <div>
    <div style="font-size:28px;font-weight:700;color:#0f766e;line-height:1.15">Ask your documents</div>
    <div style="font-size:14px;color:#475569;margin-top:3px">Answers come only from the PDFs,
      with the page they came from</div>
  </div>
</div>
"""
FORCE_LIGHT = ("() => { const u = new URL(window.location.href); if (u.searchParams.get('__theme') !== 'light') "
               "{ u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }")


class AskView(NamedTuple):
    status: str
    answer: str = ""
    source: str = ""
    info: str = ""
    checked: str = ""
    pages: list | None = None


class UploadView(NamedTuple):
    status: str
    collection: dict
    note: dict


def stage_text(job: dict) -> str:
    status = job["status"]
    if status == "queued":
        return f"Queued: place {job.get('queue_position')}"
    if status == "done":
        return "Done"
    if status == "failed":
        return f"Failed: {job.get('error')}"
    stage, p = job.get("stage"), job.get("progress") or {}
    text = STAGES.get(stage, stage or "Starting")
    if stage in COUNTED and p.get("done") and p.get("total"):
        text += f" {p['done']} of {p['total']}"
    return text


def error_text(e: ApiError) -> str:
    if e.status == 429:
        return f"The queue is full. Try again in {e.retry_after or 60} s."
    return f"Error: {e.message}"


def checked_table(rows: list[tuple[str, str]]) -> str:
    """Markdown table of the retrieved pages and the note from each one."""
    if not rows:
        return ""
    def clean(t):
        return " ".join(str(t).split()).replace("|", "\\|")

    lines = ["| # | Page | Note |", "|---|---|---|"]
    lines += [f"| {i} | {clean(label)} | {clean(note)} |" for i, (label, note) in enumerate(rows, 1)]
    return "\n".join(lines)


def _partial_table(partial: dict | None) -> str:
    partial = partial or {}
    notes = {n["page_id"]: n["note"] for n in partial.get("notes") or []}
    return checked_table([(r["label"], notes.get(r["page_id"], "…")) for r in partial.get("retrieved") or []])


def _follow(api: ApiClient, jid: str, poll_s: float, max_wait_s: float, view) -> Iterator:
    """Poll a job and yield a new view when it changes. Returns the finished job, or None after max_wait_s."""
    end, shown = time.monotonic() + max_wait_s, None
    while True:
        job = api.job(jid)
        if job["status"] in ("done", "failed"):
            return job
        if time.monotonic() > end:
            return None
        now = view(job)
        if now != shown:
            yield now
            shown = now
        time.sleep(poll_s)


def ask_flow(api: ApiClient, question: str | None, cid: str | None, poll_s: float = POLL_S,
             max_wait_s: float = MAX_WAIT_S) -> Iterator[AskView]:
    question = (question or "").strip()
    if not question:
        yield AskView("Type a question.")
        return
    if not cid:
        yield AskView("Pick a collection.")
        return
    try:
        jid = api.ask(cid, question)
        job = yield from _follow(api, jid, poll_s, max_wait_s,
                                 lambda j: AskView(stage_text(j), checked=_partial_table(j.get("partial"))))
        if job is None:
            yield AskView(f"The UI stopped waiting after {max_wait_s / 60:.0f} min. Job {jid} can still finish.")
            return
        if job["status"] == "failed":
            yield AskView(stage_text(job))
            return
        yield done_view(api, job["result"])
    except ApiError as e:
        yield AskView(error_text(e))


def done_view(api: ApiClient, res: dict) -> AskView:
    labels = res.get("labels") or {}

    def label(pid):
        return labels.get(pid, pid)

    if res.get("found"):
        shown, answer, value = res["cited"] or res["retrieved"][:1], res["answer"], res.get("short") or ""
        source = "; ".join(label(p) for p in shown)
    else:
        shown, answer, value = res["retrieved"][:2], "Not found in these documents.", ""
        source = "Closest pages checked: " + "; ".join(label(p) for p in shown)
    info = f"{res['total_s']:.1f} s · read as {res['used']}" + (" · from cache" if res.get("cached") else "")
    pages = [(Image.open(io.BytesIO(api.page_png(p, value))), label(p)) for p in shown]
    checked = checked_table([(label(p), n) for p, n in zip(res["retrieved"], res.get("notes") or [])])
    return AskView("Done", answer, source, info, checked, pages)


def collection_choices(api: ApiClient) -> tuple[list[tuple[str, str]], str]:
    cols = api.collections()
    choices = [(f"{c['name']} ({c['pages']} pages)", c["id"]) for c in cols if c["status"] == "ready"]
    waiting = [f"{c['name']} ({c['status']}" + (f": {c['error']}" if c.get("error") else "") + ")"
               for c in cols if c["status"] != "ready"]
    return choices, ("Not ready: " + "; ".join(waiting)) if waiting else ""


def documents_table(api: ApiClient, cid: str | None) -> tuple[list[list], str]:
    if not cid:
        return [], ""
    docs = api.collection(cid)["documents"]
    pages = sum(d["pages"] for d in docs)
    return [[d["label"], d["pages"]] for d in docs], f"{len(docs)} document{'s' * (len(docs) != 1)}, {pages} pages"


def upload_flow(api: ApiClient, path: str | None, name: str | None, poll_s: float = POLL_S,
                max_wait_s: float = MAX_WAIT_S) -> Iterator[UploadView]:
    same = gr.update()
    if not path:
        yield UploadView("Choose a PDF file first.", same, same)
        return
    pdf = Path(path)
    name = ((name or "").strip() or pdf.stem)[:80]
    try:
        cid, jid = api.upload(pdf.name, pdf.read_bytes(), name)
        job = yield from _follow(api, jid, poll_s, max_wait_s, lambda j: UploadView(stage_text(j), same, same))
        if job is None:
            yield UploadView(f"The UI stopped waiting after {max_wait_s / 60:.0f} min. Job {jid} can still finish.",
                             same, same)
            return
        if job["status"] == "failed":
            yield UploadView(f"Upload failed: {job['error']}", same, same)
            return
        pages = sum(d["pages"] for d in api.collection(cid)["documents"])
        choices, note = collection_choices(api)
        yield UploadView(f"Ready: {name} ({pages} pages)", gr.update(choices=choices, value=cid), gr.update(value=note))
    except ApiError as e:
        yield UploadView(error_text(e) if e.status == 429 else f"Upload failed: {e.message}", same, same)


def build_ui(api: ApiClient, poll_s: float = POLL_S) -> gr.Blocks:
    with gr.Blocks(title="Ask your documents", analytics_enabled=False) as ui:
        gr.HTML(HEADER)
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(label="Question", lines=3, elem_id="question",
                                      placeholder="Ask about any number, table or statement in the documents")
                ask = gr.Button("Ask", variant="primary", elem_id="ask")
                collection = gr.Dropdown(label="Collection", choices=START_CHOICES, value=SITREPS, elem_id="collection")
                note = gr.Markdown(elem_id="not-ready")
                with gr.Accordion("Documents in this collection", open=False) as docs_box:
                    docs = gr.Dataframe(headers=["Document", "Pages"], interactive=False, wrap=True, max_height=220)
                gr.Examples(EXAMPLES, inputs=[question, collection], examples_per_page=4)
                with gr.Accordion("Upload a PDF (at most 30 MB and 50 pages)", open=False):
                    pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath", elem_id="upload-file")
                    name = gr.Textbox(label="Name (optional)", max_lines=1, elem_id="upload-name")
                    upload = gr.Button("Upload", elem_id="upload")
                    upload_status = gr.Markdown(elem_id="upload-status")
            with gr.Column(scale=3):
                status = gr.Markdown(elem_id="status")
                answer = gr.Textbox(label="Answer", lines=3, interactive=False, elem_id="answer")
                source = gr.Textbox(label="Source", lines=1, interactive=False, elem_id="source")
                info = gr.Markdown(elem_id="info")
                with gr.Row(equal_height=True):
                    gr.Markdown("**Cited page** &nbsp;<sub>click the page to open it large</sub>")
                    minus = gr.Button("−", size="sm", min_width=44, scale=0)
                    plus = gr.Button("+", size="sm", min_width=44, scale=0)
                gallery = gr.Gallery(show_label=False, columns=1, height=440, object_fit="contain", elem_id="pages")
                page_h = gr.State(440)
                with gr.Accordion("Pages checked", open=False):
                    checked = gr.Markdown(elem_id="checked")

        def on_ask(q, cid):
            yield from ask_flow(api, q, cid, poll_s)

        def on_upload(path, label):
            yield from upload_flow(api, path, label, poll_s)

        def on_load():
            choices, waiting = collection_choices(api)
            ids = [c[1] for c in choices]
            return gr.update(choices=choices, value=SITREPS if SITREPS in ids else (ids or [None])[0]), waiting

        def on_collection(cid):
            rows, summary = documents_table(api, cid)
            return rows, gr.update(label=f"Documents in this collection: {summary}" if summary else
                                   "Documents in this collection")

        def resize(h, step):
            h = max(300, min(1100, h + step))
            return h, gr.update(height=h)

        outputs = [status, answer, source, info, checked, gallery]
        ask.click(on_ask, [question, collection], outputs)
        question.submit(on_ask, [question, collection], outputs)
        upload.click(on_upload, [pdf, name], [upload_status, collection, note])
        ui.load(on_load, None, [collection, note])
        collection.change(on_collection, collection, [docs, docs_box])
        minus.click(lambda h: resize(h, -80), page_h, [page_h, gallery])
        plus.click(lambda h: resize(h, 80), page_h, [page_h, gallery])
    ui.queue(default_concurrency_limit=10)  # the API queue (10 waiting, then 429) is the real limit
    return ui


def mount_ui(app: FastAPI, settings: Settings) -> None:
    """Mount the UI at /ui behind a Gradio login (user `vdqa`, password VDQA_UI_PASSWORD)."""
    api = ApiClient(f"http://127.0.0.1:{settings.api_port}", settings.api_key)
    password = settings.ui_password.encode()

    def login(user: str, pw: str) -> bool:
        ok_user = secrets.compare_digest(user.encode(), USER.encode())
        ok_pw = secrets.compare_digest(pw.encode(), password)
        return ok_user and ok_pw

    gr.mount_gradio_app(app, build_ui(api), path="/ui", auth=login,
                        auth_message="User name: vdqa. Password: the UI password (VDQA_UI_PASSWORD).",
                        footer_links=[], run_history=False, max_file_size="30mb",
                        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), js=FORCE_LIGHT)
