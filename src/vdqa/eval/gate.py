"""Gate run: ask the gate set through the public API, score the answers, and decide pass or block."""
import datetime
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from vdqa.answers import score_answer

ROOT = Path(__file__).resolve().parents[3]
GATE_SET = ROOT / "eval" / "gate_set.json"
QUESTIONS = ROOT / "data" / "sitrep_test_questions.json"
ACCEPTED = ROOT / "eval" / "accepted.json"
MARGIN = 2
JOB_TIMEOUT_S = 900
GET_TRIES = 4
GET_RETRY_WAIT_S = 5.0


class GateError(Exception):
    """The gate cannot run, for example because the API service is down."""


@dataclass
class Row:
    qid: str
    type: str
    question: str
    gold: str
    answer: str = ""
    short: str = ""
    correct: int = 0
    retrieved: list | None = None
    gold_pages: list | None = None
    hit: int | None = None
    used: str = ""
    total_s: float | None = None
    tokens: int | None = None
    output_tokens: int | None = None
    pipeline_version: str = ""
    job_id: str = ""
    error: str | None = None


def load_gate_set(path: Path = GATE_SET, questions: Path = QUESTIONS) -> tuple[str, list[dict]]:
    g = json.loads(Path(path).read_text())
    by_id = {q["id"]: q for q in json.loads(Path(questions).read_text())["questions"]}
    missing = [i for i in g["ids"] if i not in by_id]
    if missing:
        raise GateError(f"gate set ids not in the test questions: {missing}")
    return g["name"], [by_id[i] for i in g["ids"]]


def _get(http: httpx.Client, path: str) -> httpx.Response:
    """GET with a few retries on a network error or a 5xx answer. Other errors raise at once."""
    for i in range(GET_TRIES):
        try:
            r = http.get(path)
            if r.status_code < 500 or i == GET_TRIES - 1:
                r.raise_for_status()
                return r
        except httpx.TransportError:
            if i == GET_TRIES - 1:
                raise
        time.sleep(GET_RETRY_WAIT_S)


def wait_ready(http: httpx.Client, collection_id: str = "who-sitreps", timeout_s: float = 1800,
               poll_s: float = 2.0) -> None:
    end = time.monotonic() + timeout_s
    while True:
        r = _get(http, "/v1/collections")
        col = next((c for c in r.json() if c["id"] == collection_id), None)
        if col is None:
            raise GateError(f"no collection {collection_id}")
        if col["status"] == "ready":
            return
        if col["status"] == "failed":
            raise GateError(f"{collection_id} failed: {col.get('error')}")
        if time.monotonic() > end:
            raise GateError(f"{collection_id} is not ready after {timeout_s:.0f} s")
        time.sleep(poll_s)


def _submit(http: httpx.Client, body: dict, wait_s: float = 600) -> str:
    end = time.monotonic() + wait_s
    while True:
        r = http.post("/v1/questions", json=body)
        if r.status_code == 429 and time.monotonic() < end:  # queue full: wait as the API asks
            time.sleep(float(r.headers.get("Retry-After", 30)))
            continue
        r.raise_for_status()
        return r.json()["job_id"]


def _poll(http: httpx.Client, jid: str, poll_s: float) -> dict:
    end = time.monotonic() + JOB_TIMEOUT_S
    while time.monotonic() < end:
        job = _get(http, f"/v1/jobs/{jid}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(poll_s)
    return {"status": "failed", "error": f"no result after {JOB_TIMEOUT_S} s"}


def _ask(http: httpx.Client, q: dict, collection_id: str, poll_s: float) -> Row:
    gold_pages = list(q.get("gold_pages") or [])
    row = Row(q["id"], q["type"], q["question"], q["gold"], gold_pages=gold_pages, hit=0 if gold_pages else None)
    try:
        row.job_id = _submit(http, {"collection_id": collection_id, "question": q["question"], "no_cache": True})
        job = _poll(http, row.job_id, poll_s)
    except httpx.HTTPError as e:
        row.error = f"{type(e).__name__}: {e}"
        return row
    if job["status"] != "done":
        row.error = job.get("error") or "failed"
        return row
    res = job["result"]
    row.answer, row.short, row.used = res["answer"], res["short"], res["used"]
    row.retrieved = list(res["retrieved"])
    row.correct = score_answer(res["short"] or res["answer"], q["gold"])  # the notebook benchmark call
    row.hit = int(bool(set(row.retrieved) & set(gold_pages))) if gold_pages else None
    row.total_s, row.tokens, row.output_tokens = res.get("total_s"), res.get("tokens"), res.get("output_tokens")
    row.pipeline_version = res.get("pipeline_version", "")
    return row


def run_gate(http: httpx.Client, questions: list[dict], collection_id: str = "who-sitreps", poll_s: float = 1.0,
             on_row=None) -> list[Row]:
    """One question at a time, with no_cache, so the run measures the pipeline itself."""
    rows = []
    for q in questions:
        rows.append(_ask(http, q, collection_id, poll_s))
        if on_row:
            on_row(rows[-1])
    return rows


def _mean(values: list) -> float | None:
    return round(statistics.mean(values), 2) if values else None


def summarize(rows: list[Row], gpu_usd_per_h: float) -> dict:
    n, ok = len(rows), [r for r in rows if r.error is None]
    hit_rows = [r for r in rows if r.hit is not None]
    secs = sorted(r.total_s for r in ok if r.total_s is not None)
    versions = {r.pipeline_version for r in ok if r.pipeline_version}
    correct, hits = sum(r.correct for r in rows), sum(r.hit for r in hit_rows)
    mean_s = statistics.mean(secs) if secs else None
    return {
        "n": n, "correct": correct, "exact_match": round(correct / n, 3) if n else None,
        "hit_n": len(hit_rows), "hits": hits, "hit_rate": round(hits / len(hit_rows), 3) if hit_rows else None,
        "failed": n - len(ok),
        "median_s": round(statistics.median(secs), 2) if secs else None,
        "p95_s": secs[math.ceil(0.95 * len(secs)) - 1] if secs else None,  # nearest rank
        "tokens_per_q": _mean([r.tokens for r in ok if r.tokens is not None]),
        "output_tokens_per_q": _mean([r.output_tokens for r in ok if r.output_tokens is not None]),
        "gpu_usd_per_q": round(mean_s * gpu_usd_per_h / 3600, 5) if mean_s is not None else None,
        "pipeline_version": versions.pop() if len(versions) == 1 else ("mixed" if versions else None),
    }


def decide(summary: dict, gate_name: str, accepted: dict | None, margin: int = MARGIN) -> tuple[bool, list[str]]:
    """Block on 2 or more fewer correct answers or retrieval hits than the accepted run. Returns (passed, reasons)."""
    reasons = []
    if summary.get("pipeline_version") == "mixed":
        reasons.append("two pipeline versions in one run")
    if accepted is None:
        return not reasons, reasons
    if accepted.get("gate_set") != gate_name or accepted.get("n") != summary["n"]:
        reasons.append(f"gate set changed ({accepted.get('gate_set')} with {accepted.get('n')} questions, now "
                       f"{gate_name} with {summary['n']}): delete eval/accepted.json and run again with --accept")
        return False, reasons
    for key, label in (("correct", "correct answers"), ("hits", "retrieval hits")):
        drop = accepted[key] - summary[key]
        if drop >= margin:
            reasons.append(f"{drop} fewer {label} than the accepted run ({summary[key]} against {accepted[key]})")
    return not reasons, reasons


def accepted_record(summary: dict, gate_name: str, wandb_url: str | None) -> dict:
    keys = ("pipeline_version", "n", "correct", "hit_n", "hits")
    return {"gate_set": gate_name, **{k: summary[k] for k in keys}, "wandb_run": wandb_url,
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")}


def summary_markdown(out: dict, accepted: dict | None) -> str:
    """The gate result as a short Markdown table, for the GitHub Actions run page."""
    s, a = out["summary"], accepted or {}
    rows = [("Correct answers", f"{s['correct']} of {s['n']}", f"{a.get('correct', '-')} of {a.get('n', '-')}"),
            ("Retrieval hits", f"{s['hits']} of {s['hit_n']}", f"{a.get('hits', '-')} of {a.get('hit_n', '-')}"),
            ("Failed questions", s["failed"], ""), ("Median time", f"{s['median_s']} s", ""),
            ("GPU cost per question", f"${s['gpu_usd_per_q']}", "")]
    lines = [f"### Gate {out['gate_set']}: {'PASS' if out['passed'] else 'BLOCK'}", "",
             "| | This run | Accepted run |", "|---|---|---|", *[f"| {k} | {v} | {b} |" for k, v, b in rows], ""]
    lines += [f"- {r}" for r in out["reasons"]]
    if out.get("wandb_url"):
        lines.append(f"- W&B run: {out['wandb_url']}")
    return "\n".join(lines) + "\n"


def print_row(r: Row) -> None:
    mark = "correct" if r.correct else "wrong  "
    hit = {1: "hit ", 0: "miss", None: "-   "}[r.hit]
    tail = f"error: {r.error}" if r.error else f"short={r.short!r} gold={r.gold!r} {r.total_s} s"
    print(f"{r.qid}  {mark}  {hit}  {tail}", flush=True)


def gate_run(http: httpx.Client, accepted: dict | None, accept: bool, gpu_usd_per_h: float, use_wandb: bool = True,
             on_row=print_row, accept_tag: str = "accepted") -> dict:
    """The whole gate: wait for the collection, ask, score, decide, log to W&B. GateError if it cannot run."""
    gate_name, questions = load_gate_set()
    wait_ready(http)
    rows = run_gate(http, questions, on_row=on_row)
    summary = summarize(rows, gpu_usd_per_h)
    passed, reasons = decide(summary, gate_name, accepted)
    if accept and summary["failed"]:
        reasons.append(f"{summary['failed']} question(s) failed, so this run cannot become the accepted run")
    accept = accept and passed and not summary["failed"]
    url = None
    if use_wandb:
        from vdqa.eval import wandb_log
        url = wandb_log.log_gate(rows, summary, passed, reasons, gate_name, accept, gpu_usd_per_h, accept_tag)
    return {"gate_set": gate_name, "summary": summary, "passed": passed, "reasons": reasons, "wandb_url": url,
            "record": accepted_record(summary, gate_name, url) if accept else None,
            "rows": [asdict(r) for r in rows]}
