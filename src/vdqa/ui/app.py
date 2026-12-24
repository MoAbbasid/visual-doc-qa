"""Gradio UI at /ui. It is one client of the public API: every call goes over HTTP with the API key.
The handlers are plain `def` generators. Gradio runs them in its thread pool, so a call from a handler
to the API in the same process cannot block the server's event loop."""
import html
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
REFRESH_S = 2.0  # the loading status line, while a collection has an ingest or restore job
MAX_WAIT_S = 20 * 60

STAGES = {
    "waiting_for_model": "The models are loading",
    "restoring": "Loading saved page",
    "downloading": "Downloading file",
    "retrieving": "Finding pages",
    "reading": "Reading page",
    "combining": "Writing the answer",
    "rereading_images": "Reading the pages again as images, page",
    "rendering": "Rendering page",
    "parsing": "Parsing document",
    "embedding": "Embedding page",
}
COUNTED = {"downloading", "reading", "rereading_images", "rendering", "parsing", "embedding", "restoring"}
LOADING_TEXT = "This collection is still loading. Ask again when it is ready."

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
<div class="vdqa-head">
  <svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true">
    <rect x="8" y="4" width="26" height="34" rx="2" fill="#ffffff" stroke="#1b2430" stroke-width="2.4"/>
    <rect x="12" y="11.5" width="15" height="5" fill="#ffe45c"/>
    <path d="M13 14h13M13 21h13M13 27h8" stroke="#1b2430" stroke-width="2.2" stroke-linecap="round"/>
    <circle cx="32" cy="32" r="7.5" fill="#ffffff" stroke="#1b2430" stroke-width="2.8"/>
    <path d="M37.5 37.5l6 6" stroke="#1b2430" stroke-width="3.4" stroke-linecap="round"/>
  </svg>
  <div>
    <h1>Ask your documents</h1>
    <p>Every answer comes from the PDFs, with the page it came from and the value marked on it.</p>
  </div>
</div>
"""
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"
INK, PAPER, SHEET, RULE, MUTED, MARKER = "#1b2430", "#eef1f4", "#ffffff", "#d3d9e0", "#5b6672", "#ffe45c"
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
.gradio-container {max-width: 1360px !important}
.vdqa-head {display: flex; align-items: center; gap: 14px; padding: 10px 0 6px}
.vdqa-head h1 {font-family: 'Source Serif 4', Georgia, serif; font-size: 34px; font-weight: 600; color: #1b2430;
               margin: 0; line-height: 1.1; letter-spacing: -0.01em}
.vdqa-head p {font-size: 15px; color: #5b6672; margin: 4px 0 0}
#answer {border-left: 6px solid #ffe45c !important; background: #fffbe0 !important}
#answer textarea {font-family: 'Source Serif 4', Georgia, serif !important; font-size: 21px !important;
                  line-height: 1.45 !important; color: #1b2430 !important; background: transparent !important}
#source textarea {color: #5b6672 !important; font-size: 15px !important}
#status {font-size: 14px; color: #5b6672; min-height: 22px}
#pages {background: #e4e8ec !important; border: none !important}
#pages img {box-shadow: 0 1px 2px rgba(27,36,48,.18), 0 8px 24px rgba(27,36,48,.14); background: #fff}
#ask {font-size: 17px !important; letter-spacing: 0.01em}
.vdqa-loading {display: grid; grid-template-columns: 16px 1fr; gap: 4px 8px; align-items: center; margin: 6px 0;
               font-size: 14px}
.vdqa-loading progress {grid-column: 2; width: 100%; height: 6px; accent-color: #1b2430}
.vdqa-spin {width: 14px; height: 14px; box-sizing: border-box; border: 2px solid #d3d9e0; border-top-color: #1b2430;
            border-radius: 50%; animation: vdqa-spin 0.8s linear infinite}
@keyframes vdqa-spin {to {transform: rotate(360deg)}}
"""


def make_theme() -> gr.themes.Base:
    """Paper, ink and one highlighter yellow: the same yellow that marks the value on the cited page."""
    sans = [gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"]
    return gr.themes.Base(primary_hue="slate", neutral_hue="slate", font=sans, radius_size="sm").set(
        body_background_fill=PAPER, body_text_color=INK, background_fill_primary=PAPER,
        background_fill_secondary=PAPER, border_color_primary=RULE,
        block_background_fill=SHEET, block_border_color=RULE, block_border_width="1px", block_shadow="none",
        block_radius="4px", block_label_background_fill="transparent", block_label_text_color=MUTED,
        block_label_text_weight="600", block_label_text_size="13px", block_label_border_width="0px",
        block_title_text_color=MUTED, block_title_text_weight="600",
        input_background_fill=SHEET, input_border_color=RULE, input_border_color_focus=INK,
        input_shadow="none", input_shadow_focus=f"0 0 0 3px {MARKER}",
        button_primary_background_fill=INK, button_primary_background_fill_hover="#2c3a4b",
        button_primary_text_color="#ffffff", button_primary_border_color=INK,
        button_secondary_background_fill=SHEET, button_secondary_border_color=RULE, button_secondary_text_color=INK,
        color_accent=INK, color_accent_soft=MARKER, link_text_color=INK, loader_color=INK,
        table_even_background_fill=SHEET, table_odd_background_fill="#f6f8fa", table_border_color=RULE,
    )


class AskView(NamedTuple):
    status: str
    answer: str = ""
    source: str = ""
    info: str = ""
    checked: str = ""
    pages: list | None = None


class RefreshView(NamedTuple):
    collection: dict
    status: str
    docs: list
    docs_box: dict
    ask: dict
    timer: dict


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
    if e.status == 409 and "ingesting" in e.message:
        return LOADING_TEXT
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


def collection_choices(cols: list[dict]) -> list[tuple[str, str]]:
    """All collections, with their state, so an example can pick one that still loads."""
    def state(c):
        return f"{c['pages']} pages" if c["status"] == "ready" else ("failed" if c["status"] == "failed" else "loading")

    return [(f"{c['name']} ({state(c)})", c["id"]) for c in cols]


def status_html(cols: list[dict]) -> str:
    """One line for each collection that is not ready: spinner, stage and progress bar. Empty when all are ready."""
    lines = []
    for c in cols:
        if c["status"] == "ready":
            continue
        name, job = html.escape(c["name"]), c.get("job")
        if job:
            p = job.get("progress") or {}
            bar = (f'<progress value="{p["done"]}" max="{p["total"]}"></progress>' if p.get("done") and p.get("total")
                   else "<progress></progress>")  # no value: the bar moves, with no count
            lines.append(f'<div class="vdqa-loading"><span class="vdqa-spin"></span>'
                         f'<span>{name}: {html.escape(stage_text(job))}</span>{bar}</div>')
        else:
            error = f" ({html.escape(c['error'])})" if c.get("error") else ""
            lines.append(f'<div class="vdqa-loading"><span></span><span>{name}: {html.escape(c["status"])}{error}</span></div>')
    return "".join(lines)


def documents_table(api: ApiClient, cid: str | None) -> tuple[list[list], str]:
    if not cid:
        return [], ""
    docs = api.collection(cid)["documents"]
    pages = sum(d["pages"] for d in docs)
    return [[d["label"], d["pages"]] for d in docs], f"{len(docs)} document{'s' * (len(docs) != 1)}, {pages} pages"


def refresh_view(api: ApiClient, cid: str | None) -> RefreshView:
    """The collection list, the loading status, the documents table and the Ask state, for the chosen collection.
    The page calls it at load, every REFRESH_S while a collection has a job, and when the collection changes."""
    cols = api.collections()
    by_id = {c["id"]: c for c in cols}
    collection = gr.update(choices=collection_choices(cols))
    if cid not in by_id:  # first load, or the collection is gone. Else never set the value: a late timer tick
        cid = SITREPS if SITREPS in by_id else (cols[0]["id"] if cols else None)  # would undo the user's pick
        collection = gr.update(choices=collection_choices(cols), value=cid)
    ready = bool(cid) and by_id[cid]["status"] == "ready"
    rows, summary = documents_table(api, cid) if ready else ([], "")
    return RefreshView(
        collection=collection,
        status=status_html(cols),
        docs=rows,
        docs_box=gr.update(label=f"Documents in this collection: {summary}" if summary else "Documents in this collection"),
        ask=gr.update(interactive=ready),
        timer=gr.update(active=any(c.get("job") for c in cols)),
    )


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
        cols = api.collections()
        yield UploadView(f"Ready: {name} ({pages} pages)", gr.update(choices=collection_choices(cols), value=cid),
                         status_html(cols))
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
                loading = gr.HTML(elem_id="loading")
                timer = gr.Timer(REFRESH_S, active=False)
                with gr.Accordion("Documents in this collection", open=False) as docs_box:
                    docs = gr.Dataframe(headers=["Document", "Pages"], interactive=False, wrap=True, max_height=220,
                                        elem_id="docs")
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

        def on_refresh(cid=None):
            return refresh_view(api, cid)

        def resize(h, step):
            h = max(300, min(1100, h + step))
            return h, gr.update(height=h)

        outputs = [status, answer, source, info, checked, gallery]
        quiet = {"show_progress": "hidden"}  # the status line shows each step: no Gradio spinner on the boxes
        ask.click(on_ask, [question, collection], outputs, **quiet)
        question.submit(on_ask, [question, collection], outputs, **quiet)
        upload.click(on_upload, [pdf, name], [upload_status, collection, loading], **quiet)
        refreshed = [collection, loading, docs, docs_box, ask, timer]
        ui.load(on_refresh, None, refreshed)
        timer.tick(on_refresh, collection, refreshed)
        collection.change(on_refresh, collection, refreshed)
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
                        theme=make_theme(), js=FORCE_LIGHT, css=CSS)
