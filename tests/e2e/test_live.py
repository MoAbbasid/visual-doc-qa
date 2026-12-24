"""End-to-end: the model service and the API service run as two processes, started with the same commands as
deploy/modal_app.py, with fake models and small local PDFs. Run with VDQA_E2E=1 (the CI e2e job does)."""
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY, PASSWORD = "e2e-key", "e2e-password"


def write_pdf(path: Path, pages: int, text: str = "Total 37,477 cases") -> Path:
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{text} for the week ending 27 November 2022 (page {i + 1})")
    doc.save(path)
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, seconds: float, what: str, logs: Path) -> None:
    end = time.time() + seconds
    while time.time() < end:
        try:
            if check():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    tails = "\n".join(f"--- {p.name}\n{p.read_text()[-3000:]}" for p in sorted(logs.glob("*.log")))
    raise TimeoutError(f"{what} not ready after {seconds} s\n{tails}")


@pytest.fixture(scope="session")
def live(tmp_path_factory, request):
    if os.environ.get("VDQA_E2E") != "1":
        pytest.skip("set VDQA_E2E=1 to run the end-to-end tests")
    tmp = tmp_path_factory.mktemp("e2e")
    builtin = tmp / "builtin"
    write_pdf(builtin / "sitreps" / "sitrep_092.pdf", 5)
    write_pdf(builtin / "examples" / "example.pdf", 2, "GDP growth 4.5")
    api_port, model_port = free_port(), free_port()
    env = {**os.environ, "VDQA_API_KEY": KEY, "VDQA_UI_PASSWORD": PASSWORD, "VDQA_FAKE_MODELS": "1", "VDQA_FAKE_DELAY_S": "0.3",
           "VDQA_DATA_DIR": str(tmp / "data"), "VDQA_BUILTIN_DIR": str(builtin),
           "VDQA_API_PORT": str(api_port), "VDQA_MODEL_PORT": str(model_port),
           "VDQA_MODEL_URL": f"http://127.0.0.1:{model_port}"}
    logs = tmp / "logs"
    logs.mkdir()
    procs = []
    for module in ("vdqa.modelserver", "vdqa.api"):
        out = open(logs / f"{module}.log", "w")
        procs.append(subprocess.Popen([sys.executable, "-m", module], env=env, stdout=out, stderr=subprocess.STDOUT))
    url = f"http://127.0.0.1:{api_port}"
    try:
        wait_for(lambda: httpx.get(f"{url}/readyz").status_code == 200, 60, "the model service", logs)
        cols = lambda: httpx.get(f"{url}/v1/collections", headers={"X-API-Key": KEY}).json()  # noqa: E731
        wait_for(lambda: {c["status"] for c in cols()} == {"ready"}, 60, "the built-in collections", logs)
        out_dir = ROOT / "e2e_out"
        out_dir.mkdir(exist_ok=True)
        yield SimpleNamespace(url=url, key=KEY, password=PASSWORD, out=out_dir,
                              upload_pdf=write_pdf(tmp / "upload" / "E2E report.pdf", 3))
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(10)
        if request.session.testsfailed:
            for p in sorted(logs.glob("*.log")):
                print(f"\n--- {p.name}\n{p.read_text()[-5000:]}")

def test_smoke_script_passes(live):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke.py"), "--url", live.url, "--key", live.key,
                        "--upload", str(live.upload_pdf), "--wait-minutes", "2"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_ui_in_a_browser(live):
    sync_api = pytest.importorskip("playwright.sync_api")
    expect = sync_api.expect
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, color_scheme="dark")
        loads = []
        page.on("framenavigated", lambda f: loads.append(f.url) if f == page.main_frame else None)
        try:
            page.goto(f"{live.url}/")
            page.get_by_label("username").wait_for()
            assert not page.evaluate("document.body.classList.contains('dark')")  # login page light on a dark Mac
            page.get_by_label("username").fill("vdqa")
            page.get_by_label("password").fill(live.password)
            page.get_by_role("button", name="Login").click()

            page.locator("#question textarea").fill("How many cases?")
            assert len(loads) == 2, loads  # "/" -> login form, then one load after login; a third load wipes the text
            page.wait_for_function("!document.body.classList.contains('dark')", timeout=5_000)  # light on a dark Mac
            page.get_by_text("Documents in this collection").click()  # filled at the first load, before any change
            expect(page.locator("#docs")).to_contain_text("WHO Malaysia COVID-19 Situation Report 92")
            expect(page.locator("#ask")).to_be_enabled()
            page.locator("#ask").click()
            expect(page.locator("#status")).to_contain_text("Reading page", timeout=10_000)  # the stage line moves
            expect(page.locator("#status")).to_contain_text("Done", timeout=30_000)
            expect(page.locator("#answer textarea")).to_have_value("37,477 new cases.")
            expect(page.locator("#source textarea")).to_have_value(
                re.compile(r"^WHO Malaysia COVID-19 Situation Report 92, week ending 27 November 2022 \(page \d\)$"))
            expect(page.locator("#pages img").first).to_be_visible()
            assert page.get_by_text("Use via API").count() == 0
            page.get_by_text("Pages checked").click()
            expect(page.locator("#checked")).to_contain_text("Value 37,477 (fake note)")
            page.screenshot(path=str(live.out / "ask.png"), full_page=True)

            page.get_by_text("Upload a PDF").click()
            page.locator("#upload-file input[type=file]").set_input_files(str(live.upload_pdf))
            page.locator("#upload-name textarea, #upload-name input").first.fill("E2E report")
            page.locator("#upload").click()
            expect(page.locator("#upload-status")).to_contain_text("Ready: E2E report (3 pages)", timeout=30_000)
            expect(page.locator("#collection input")).to_have_value("E2E report (3 pages)")
            page.screenshot(path=str(live.out / "upload.png"), full_page=True)
        except Exception:
            page.screenshot(path=str(live.out / "failure.png"), full_page=True)
            raise
        finally:
            browser.close()
