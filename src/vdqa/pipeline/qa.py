"""Answer one question: retrieve 5 pages, read each as text, combine; if NOT_FOUND, read them again as images.
The steps are the same as qa.answer() in the notebook. Only the model calls go to the model service."""
import time
from typing import Protocol

import numpy as np

from vdqa import tracing
from vdqa.answers import clean_note, is_not_found, parse_combine
from vdqa.clients.model import ModelOOM
from vdqa.pipeline.corpus import Corpus
from vdqa.pipeline.index import PageIndex
from vdqa.pipeline.prompts import (
    COMBINE_MAX_NEW,
    COMBINE_PROMPT,
    LABELS,
    MAX_PAGE_TOKENS,
    MAX_TEXT_CHARS,
    READ_MAX_NEW,
    READ_PROMPT,
    RETRY_PAGE_TOKENS,
    RETRY_TEXT_CHARS,
)


class Progress(Protocol):
    def stage(self, name: str, done: int | None = None, total: int | None = None) -> None: ...
    def partial(self, key: str, value: object) -> None: ...


def read_page(models, corpus: Corpus, question: str, pid: str, mode: str) -> dict:
    prompt = READ_PROMPT.format(label=corpus.label(pid), q=question)
    limits = [(MAX_TEXT_CHARS, MAX_PAGE_TOKENS), (RETRY_TEXT_CHARS, RETRY_PAGE_TOKENS)]
    with tracing.span("read_page", mode=mode, page_id=pid) as sp:
        for attempt, (chars, toks) in enumerate(limits):
            try:
                if mode == "text":
                    g = models.generate(prompt + "\n\nPage:\n" + corpus.text(pid, chars), [], READ_MAX_NEW)
                else:
                    g = models.generate(prompt, [corpus.image_png(pid, toks)], READ_MAX_NEW)
                note = {"note": clean_note(g.text), "s": g.seconds, "tokens": g.input_tokens,
                        "out_tokens": g.output_tokens}
                sp.set(seconds=round(g.seconds, 2), input_tokens=g.input_tokens, output_tokens=g.output_tokens,
                       retried=bool(attempt))
                sp.output(note["note"])
                return note
            except ModelOOM:
                if attempt:
                    raise


def combine(models, corpus: Corpus, question: str, pids: list[str], notes: list[dict], mode: str = "text") -> dict:
    lines = "\n".join(f"Note {lab} [{corpus.label(pid)}]: {nt['note']}" for lab, pid, nt in zip(LABELS, pids, notes))
    with tracing.span("combine", mode=mode) as sp:
        g = models.generate(COMBINE_PROMPT.format(notes=lines, q=question), [], COMBINE_MAX_NEW)
        ans, short, labs = parse_combine(g.text)
        cited = [pids[LABELS.index(x)] for x in labs if x in LABELS[:len(pids)]]
        sp.set(seconds=round(g.seconds, 2), input_tokens=g.input_tokens, output_tokens=g.output_tokens)
        sp.output({"answer": ans, "short": short, "cited": cited})
    return {"answer": ans, "short": short, "cited": cited,
            "s": sum(nt["s"] for nt in notes) + g.seconds, "tokens": sum(nt["tokens"] for nt in notes) + g.input_tokens,
            "out_tokens": sum(nt["out_tokens"] for nt in notes) + g.output_tokens}


def _read_all(models, corpus, question, pids, mode, stage, progress) -> list[dict]:
    notes = []
    for i, pid in enumerate(pids):
        progress.stage(stage, i + 1, len(pids))
        notes.append(read_page(models, corpus, question, pid, mode))
        progress.partial("notes", [{"page_id": p, "note": n["note"], "mode": mode} for p, n in zip(pids, notes)])
    return notes


def answer(models, index: PageIndex, corpus: Corpus, question: str, progress: Progress) -> dict:
    t0 = time.perf_counter()
    progress.stage("retrieving")
    with tracing.span("retrieve") as sp:
        pids = index.search(np.asarray(models.embed_question(question), dtype=np.float32))
        t_retrieve = time.perf_counter() - t0
        sp.set(seconds=round(t_retrieve, 2), page_ids=pids)
    progress.partial("retrieved", [{"page_id": p, "label": corpus.label(p)} for p in pids])

    notes = _read_all(models, corpus, question, pids, "text", "reading", progress)
    progress.stage("combining")
    out = combine(models, corpus, question, pids, notes)
    used = "text"
    if is_not_found(out["answer"]):  # fallback: the same pages as images
        notes = _read_all(models, corpus, question, pids, "image", "rereading_images", progress)
        progress.stage("combining")
        img = combine(models, corpus, question, pids, notes, mode="image")
        img["s"] += out["s"]
        img["tokens"] += out["tokens"]
        img["out_tokens"] += out["out_tokens"]
        out, used = img, "image"
    return {"answer": out["answer"], "short": out["short"], "found": not is_not_found(out["answer"]),
            "cited": out["cited"], "retrieved": pids, "used": used, "notes": [n["note"] for n in notes],
            "retrieve_s": round(t_retrieve, 2), "total_s": round(time.perf_counter() - t0, 2),
            "model_s": round(out["s"], 2), "tokens": out["tokens"], "output_tokens": out["out_tokens"]}
