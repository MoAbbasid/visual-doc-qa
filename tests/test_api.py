from conftest import poll


def test_end_to_end_upload_ask_poll_highlight(api, make_pdf):
    r = api.post("/v1/collections", files={"file": ("report.pdf", make_pdf(6))}, data={"name": "r"}).json()
    job = poll(api, r["job_id"])
    assert job["status"] == "done", job["error"]

    def ask(q):
        return api.post("/v1/questions", json={"collection_id": r["collection_id"], "question": q}).json()

    job = poll(api, ask("How many cases?")["job_id"])
    assert job["status"] == "done", job["error"]
    res = job["result"]
    assert res["short"] == "37477" and res["cached"] is False and set(res["cited"]) <= set(res["retrieved"])
    img = api.get(f"/v1/pages/{res['cited'][0]}/image", params={"highlight": res["short"]})
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert api.get(f"/v1/jobs/{ask('how many  cases?')['job_id']}").json()["result"]["cached"] is True
    cols = {c["id"]: c for c in api.get("/v1/collections").json()}
    assert cols["who-sitreps"]["status"] == "ready" and cols["who-sitreps"]["pages"] == 5
