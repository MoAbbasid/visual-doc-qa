import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from conftest import not_found_script

from vdqa import tracing


@pytest.fixture(autouse=True)
def tracing_off_after():
    yield
    tracing.reset()


def test_question_trace_has_one_span_per_step(worker_env, recorder):
    worker_env.backend.script = not_found_script
    job = worker_env.wait(worker_env.ask("q"))
    assert [n for n, _ in recorder.spans] == ["retrieve"] + ["read_page"] * 5 + ["combine"] + ["read_page"] * 5 + ["combine"]
    name, tags = recorder.roots[-1]
    assert name == "question" and tags["job_id"] == job["id"] and tags["cache"] == "miss"
    assert all({"input_tokens", "output_tokens", "page_id"} <= a.keys() for n, a in recorder.spans if n == "read_page")


def test_unreachable_wandb_does_not_slow_or_fail_jobs(worker_env, monkeypatch):
    hanging = SimpleNamespace(init=lambda name: threading.Event().wait(30))  # W&B that never answers
    monkeypatch.setitem(sys.modules, "weave", hanging)
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    monkeypatch.setenv("VDQA_TRACE_PROJECT", "visual-doc-qa-traces")
    t0 = time.monotonic()
    assert tracing.configure()
    job = worker_env.wait(worker_env.ask("How many new cases?"))
    assert job["status"] == "done" and time.monotonic() - t0 < 5


def test_tracing_turns_off_fastapi_request_spans(monkeypatch):
    monkeypatch.setitem(sys.modules, "weave", SimpleNamespace(init=lambda name: threading.Event().wait(30)))
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    monkeypatch.setenv("VDQA_TRACE_PROJECT", "visual-doc-qa-traces")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    assert tracing.configure()
    assert os.environ["OTEL_SDK_DISABLED"] == "true"  # else FastAPI sends every request to the OTel provider of weave.init
