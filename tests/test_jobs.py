from vdqa.api.store import Store


def test_restart_fails_running_job_and_keeps_queue_order(tmp_path):
    s = Store(tmp_path / "db.sqlite")
    a, b, c = (s.create_job("question", {"q": i}) for i in range(3))
    s.claim_next_job()
    assert s.fail_running_jobs("service restarted") == 1
    s2 = Store(tmp_path / "db.sqlite")
    assert s2.get_job(a)["error"] == "service restarted"
    assert s2.claim_next_job()["id"] == b and s2.queue_position(c) == 1


def test_worker_waits_for_model_then_runs(worker_env):
    worker_env.backend.unavailable_next = 1
    job = worker_env.wait(worker_env.ask("How many new cases?"))
    assert job["status"] == "done", job["error"]
    assert "waiting_for_model" in worker_env.seen_stages(job["id"])
    assert job["result"]["short"] == "37477" and job["result"]["cached"] is False
