"""End-to-end check through the public API only. Python standard library only, so it runs on any machine.

Usage: VDQA_API_KEY=... python scripts/smoke.py --url https://... [--upload file.pdf]
It waits for the built-in collections, asks 4 sitrep test questions, saves the highlighted pages in smoke_out/,
and with --upload sends one PDF and asks one question about it. Exit code 0 if every job finished."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ["s01", "s13", "s23", "s45"]


class Api:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip("/"), key

    def call(self, method, path, body=None, headers=None, raw=False):
        h = {"X-API-Key": self.key, **(headers or {})}
        if isinstance(body, dict):
            body, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(self.url + path, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                return data if raw else json.loads(data or b"null")
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{method} {path} -> HTTP {e.code}: {e.read()[:300]!r}") from None

    def upload(self, path, name):
        boundary = uuid.uuid4().hex
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\n{name}\r\n'.encode(),
                 f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{Path(path).name}"\r\n'
                 f"Content-Type: application/pdf\r\n\r\n".encode() + Path(path).read_bytes() + b"\r\n",
                 f"--{boundary}--\r\n".encode()]
        return self.call("POST", "/v1/collections", b"".join(parts),
                         {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def follow(api, jid, label):
    last = None
    while True:
        job = api.call("GET", f"/v1/jobs/{jid}")
        p = job.get("progress") or {}
        now = (job["status"], job["stage"], p.get("done"))
        if now != last:
            step = f" {p['done']}/{p['total']}" if p.get("total") else ""
            print(f"  [{label}] {job['status']} {job['stage'] or ''}{step}", flush=True)
            last = now
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(1)


def wait_builtins(api, minutes):
    end, last = time.time() + minutes * 60, None
    while time.time() < end:
        cols = {c["id"]: c for c in api.call("GET", "/v1/collections") if c["builtin"]}
        state = {k: (c["status"], c["pages"]) for k, c in cols.items()}
        if state != last:
            print("  built-in collections:", state, flush=True)
            last = state
        if all(c["status"] != "ingesting" for c in cols.values()):
            return cols
        time.sleep(10)
    raise SystemExit("built-in collections are not ready in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default=os.environ.get("VDQA_API_KEY"))
    ap.add_argument("--upload")
    ap.add_argument("--upload-question", default="How many new COVID-19 cases were reported in this report?")
    ap.add_argument("--wait-minutes", type=float, default=40)
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("set VDQA_API_KEY or pass --key")
    api, ok = Api(a.url, a.key), True
    out = ROOT / "smoke_out"
    out.mkdir(exist_ok=True)
    print("health:", api.call("GET", "/healthz"))
    cols = wait_builtins(api, a.wait_minutes)
    tests = {q["id"]: q for q in json.loads((ROOT / "data" / "sitrep_test_questions.json").read_text())["questions"]}
    sys.path.insert(0, str(ROOT / "src"))
    from vdqa.answers import score_answer

    if cols["who-sitreps"]["status"] == "ready":
        for qid in QUESTIONS:
            q = tests[qid]
            print(f"\n{qid}: {q['question']}")
            r = api.call("POST", "/v1/questions", {"collection_id": "who-sitreps", "question": q["question"],
                                                   "no_cache": True})
            job = follow(api, r["job_id"], qid)
            if job["status"] != "done":
                print("  FAILED:", job["error"])
                ok = False
                continue
            res = job["result"]
            print(f"  answer: {res['answer']}\n  short: {res['short']!r}  gold: {q['gold']!r}  "
                  f"correct: {score_answer(res['short'] or res['answer'], q['gold'])}  "
                  f"read as: {res['used']}  {res['total_s']} s")
            if res["cited"]:
                pid = res["cited"][0]
                png = api.call("GET", f"/v1/pages/{urllib.parse.quote(pid)}/image?highlight="
                                      f"{urllib.parse.quote(res['short'] or '')}", raw=True)
                (out / f"{qid}.png").write_bytes(png)
    else:
        print("who-sitreps is not ready:", cols["who-sitreps"])
        ok = False

    if a.upload:
        print(f"\nupload: {a.upload}")
        r = api.upload(a.upload, Path(a.upload).stem[:80])
        job = follow(api, r["job_id"], "ingest")
        ok &= job["status"] == "done"
        if job["status"] == "done":
            q = api.call("POST", "/v1/questions", {"collection_id": r["collection_id"], "question": a.upload_question})
            job = follow(api, q["job_id"], "upload question")
            ok &= job["status"] == "done"
            print("  answer:", (job.get("result") or {}).get("answer"), "| error:", job.get("error"))
        else:
            print("  FAILED:", job["error"])
    print("\nsmoke:", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
