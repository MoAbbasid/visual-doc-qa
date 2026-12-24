"""Traces: one W&B Weave trace for each job, with one span for each pipeline step.

Tracing is on only when VDQA_TRACE_PROJECT and WANDB_API_KEY are set. It never fails a job and never makes a job
wait: weave.init runs in a background thread, and each Weave error becomes a warning in the log."""
import contextvars
import logging
import os
import threading
import time
from contextlib import contextmanager

log = logging.getLogger("vdqa.tracing")

QUIET = {"WANDB_ERROR_REPORTING": "false", "WEAVE_PRINT_CALL_LINK": "false",
         "WEAVE_IMPLICITLY_PATCH_INTEGRATIONS": "false", "OTEL_SDK_DISABLED": "true"}
RETRY_S = 60

_client = None
_stop = threading.Event()
_current: contextvars.ContextVar = contextvars.ContextVar("vdqa_trace_call", default=None)
_last_warning = 0.0


def _warn(what: str, e: Exception) -> None:
    global _last_warning
    if time.monotonic() - _last_warning > 60:  # at most one warning each minute
        _last_warning = time.monotonic()
        log.warning("tracing: %s failed: %s: %s", what, type(e).__name__, e)


def set_client(client) -> None:
    global _client
    _client = client


def reset() -> None:
    """Tracing off. The init thread stops."""
    global _stop
    _stop.set()
    _stop = threading.Event()
    set_client(None)


def project_name() -> str | None:
    project = os.environ.get("VDQA_TRACE_PROJECT", "").strip()
    if not project or not os.environ.get("WANDB_API_KEY"):
        return None
    entity = os.environ.get("WANDB_ENTITY", "").strip()
    return f"{entity}/{project}" if entity else project


def configure() -> bool:
    """Start Weave in the background. False if tracing is off."""
    name = project_name()
    if name is None:
        log.info("tracing off: set VDQA_TRACE_PROJECT and WANDB_API_KEY to turn it on")
        return False
    for k, v in QUIET.items():
        os.environ.setdefault(k, v)
    stop = _stop

    def init():
        while not stop.is_set():
            try:
                import weave

                client = weave.init(name)
                if not stop.is_set():
                    set_client(client)
                    log.info("tracing on: W&B Weave project %s", name)
                return
            except Exception as e:
                _warn("weave.init", e)
                stop.wait(RETRY_S)

    threading.Thread(target=init, daemon=True, name="vdqa-trace-init").start()
    return True


def wait_ready(timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while _client is None and time.monotonic() < end:
        time.sleep(0.2)
    return _client is not None


def flush() -> None:
    if _client is not None:
        try:
            _client.flush()
        except Exception as e:
            _warn("flush", e)


class Handle:
    """What the code inside a span uses: set() adds values to the span, output() sets its output."""

    def __init__(self, call=None):
        self.call, self.result = call, None

    def set(self, **attrs) -> None:
        if self.call is not None:
            self.call.summary.update(attrs)

    def output(self, value) -> None:
        self.result = value


@contextmanager
def _call(name: str, inputs: dict | None, attrs: dict, root: bool):
    client, call = _client, None
    if client is not None:
        try:
            call = client.create_call(op=name, inputs=inputs or {}, parent=None if root else _current.get(),
                                      attributes=attrs, use_stack=False)
        except Exception as e:
            _warn(f"start of {name}", e)
    handle = Handle(call)
    token = _current.set(call) if call is not None else None
    try:
        yield handle
    except BaseException as e:
        _finish(client, call, handle.result, e)
        raise
    finally:
        if token is not None:
            _current.reset(token)
    _finish(client, call, handle.result, None)


def _finish(client, call, output, exception) -> None:
    if call is None:
        return
    try:
        client.finish_call(call, output=output, exception=exception)
    except Exception as e:
        _warn(f"end of {call.op if hasattr(call, 'op') else 'span'}", e)


def trace(name: str, tags: dict, inputs: dict | None = None):
    """A new trace (root span). tags: job id, collection id and other facts about the whole job."""
    return _call(name, inputs, tags, root=True)


def span(name: str, inputs: dict | None = None, **attrs):
    """A child span of the current trace. No-op when tracing is off or no trace is open."""
    if _current.get() is None:
        return _noop()
    return _call(name, inputs, attrs, root=False)


@contextmanager
def _noop():
    yield Handle()
