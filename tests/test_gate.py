import httpx
import pytest

from vdqa.eval import gate, wandb_log
from vdqa.eval.gate import Row, decide, load_gate_set, run_gate, summarize, summary_markdown, wait_ready


def raising_init(**kwargs):
    raise RuntimeError("W&B is down")


def test_gate_rule():
    acc = {"gate_set": "gate-v1", "n": 30, "correct": 23, "hits": 27}

    def s(c, h):
        return {"n": 30, "correct": c, "hits": h, "pipeline_version": "p"}

    assert decide(s(22, 27), "gate-v1", acc)[0] and decide(s(25, 26), "gate-v1", acc)[0]  # one fewer is noise
    assert not decide(s(21, 27), "gate-v1", acc)[0] and not decide(s(23, 25), "gate-v1", acc)[0]
    assert not decide(s(25, 27), "gate-v2", acc)[0]  # gate set changed
    assert decide(s(0, 0), "gate-v1", None)[0]  # first run


def test_runner_scores_and_counts_hits_on_the_fake_api(api, monkeypatch):
    qs = [q for q in load_gate_set()[1] if q["id"] in ("s01", "s45", "s47")]
    wait_ready(api)
    rows = run_gate(api, qs, poll_s=0.01)
    s = summarize(rows, 1.99)
    assert [r.correct for r in rows] == [1, 0, 0] and (s["hit_n"], s["hits"]) == (2, 2) and all(r.job_id for r in rows)
    monkeypatch.setattr(wandb_log, "_init", raising_init)  # W&B fails
    assert wandb_log.log_gate(rows, s, True, [], "gate-v1", False) is None


def test_wandb_table_takes_rows_with_missing_values(tmp_path, monkeypatch, caplog):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    rows = [Row("s01", "narrative", "q1", "37477", short="37477", correct=1, retrieved=["sit:092:1"],
                gold_pages=["sit:092:1"], hit=1, total_s=4.7, tokens=900, output_tokens=40),
            Row("s47", "unanswerable", "q2", "NOT_FOUND", gold_pages=[], error="model service not ready")]
    wandb_log.log_gate(rows, summarize(rows, 1.99), True, [], "gate-v1", False)
    assert "W&B logging failed" not in caplog.text


def test_summary_markdown_shows_the_verdict_and_both_runs():
    s = {"n": 30, "correct": 21, "hit_n": 29, "hits": 29, "failed": 0, "median_s": 4.2, "gpu_usd_per_q": 0.0023}
    out = {"gate_set": "gate-v1", "summary": s, "passed": False, "reasons": ["2 fewer correct answers"],
           "wandb_url": "https://w.b/run"}
    md = summary_markdown(out, {"n": 30, "correct": 23, "hit_n": 29, "hits": 29})
    assert md.startswith("### Gate gate-v1: BLOCK")
    assert "| Correct answers | 21 of 30 | 23 of 30 |" in md and "- 2 fewer correct answers" in md and "w.b/run" in md
    assert "| Correct answers | 21 of 30 | - of - |" in summary_markdown(out, None)


def flaky(*answers):
    """An httpx client whose GETs give these answers in order: an exception, or a (status, json) pair."""
    calls = []

    def handler(request):
        calls.append(request.url.path)
        a = answers[min(len(calls), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return httpx.Response(a[0], json=a[1])

    return httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler)), calls


def test_short_network_errors_do_not_stop_the_gate(monkeypatch):
    monkeypatch.setattr(gate, "GET_RETRY_WAIT_S", 0)
    ready = (200, [{"id": "who-sitreps", "status": "ready"}])
    http, calls = flaky(httpx.ConnectError("reset"), (503, {}), ready)
    wait_ready(http, poll_s=0)
    assert len(calls) == 3
    http, _ = flaky(httpx.ReadTimeout("slow"), (200, {"status": "done", "result": {}}))
    assert gate._poll(http, "j1", 0)["status"] == "done"
    http, calls = flaky(httpx.ConnectError("down"))
    with pytest.raises(httpx.ConnectError):
        wait_ready(http, poll_s=0)  # a long outage still stops the gate
    http, calls = flaky((401, {}))
    with pytest.raises(httpx.HTTPStatusError):
        wait_ready(http, poll_s=0)
    assert len(calls) == 1  # a wrong key is not retried


def test_gate_numbers_go_to_the_run_history_so_the_charts_have_data(monkeypatch):
    pytest.importorskip("wandb")
    logged = []
    run = type("Run", (), {"summary": {}, "url": "u", "log": lambda self, d: logged.append(d), "finish": lambda self: None})()
    monkeypatch.setattr(wandb_log, "_init", lambda **kw: run)
    rows = [Row("s01", "narrative", "q1", "37477", short="37477", correct=1, total_s=4.7)]
    assert wandb_log.log_gate(rows, summarize(rows, 1.99), True, [], "gate-v1", False) == "u"
    assert {"questions", "correct", "exact_match", "median_s"} <= set(logged[0])


def test_a_cd_run_is_tagged_candidate_and_only_a_manual_accept_is_tagged_accepted(monkeypatch):
    pytest.importorskip("wandb")
    tags = []
    run = type("Run", (), {"summary": {}, "url": "u", "log": lambda self, d: None, "finish": lambda self: None})()
    monkeypatch.setattr(wandb_log, "_init", lambda **kw: tags.append(kw["tags"]) or run)
    rows = [Row("s01", "narrative", "q1", "37477", short="37477", correct=1, total_s=4.7)]
    s = summarize(rows, 1.99)
    wandb_log.log_gate(rows, s, True, [], "gate-v1", True, 1.99, "candidate")
    wandb_log.log_gate(rows, s, True, [], "gate-v1", True)
    wandb_log.log_gate(rows, s, True, [], "gate-v1", False, 1.99, "candidate")
    assert tags == [["gate", "pass", "candidate"], ["gate", "pass", "accepted"], ["gate", "pass"]]
