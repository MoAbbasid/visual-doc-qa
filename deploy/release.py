"""CD gate: start a temporary copy of the app on Modal, run the gate set on it, then stop the copy.

GitHub Actions runs this before `modal deploy` (see .github/workflows/ci.yml). From the repo folder:
    python deploy/release.py
Exit code 0 = pass (deploy), 1 = block (keep the live app), 2 = the gate cannot run.
Needs: modal and httpx, a Modal token, and eval/accepted.json (the accepted run to compare with).
On pass, eval/accepted.json is overwritten with this run (a candidate: its W&B run gets the tag "candidate").
CI keeps it only as a download; commit it to make it the new accepted run."""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_app  # noqa: E402  (the same app that `modal deploy` ships)

ROOT = Path(__file__).resolve().parent.parent
ACCEPTED = ROOT / "eval" / "accepted.json"


def wait_up(url: str, timeout_s: float = 900) -> None:
    """The first request starts the container (image pull, both services), so wait for /healthz."""
    end = time.monotonic() + timeout_s
    while True:
        try:
            if httpx.get(f"{url}/healthz", timeout=300).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > end:
            raise TimeoutError(f"the test app is not up after {timeout_s:.0f} s")
        time.sleep(10)


def main() -> int:
    if not ACCEPTED.exists():
        print("no eval/accepted.json: the gate has nothing to compare with, so no deploy")
        return 2
    print("starting the test app (a new image takes about 5 min to build)", flush=True)
    with modal_app.app.run():
        url = modal_app.serve.get_web_url().rstrip("/")
        if os.environ.get("GITHUB_ACTIONS"):
            print(f"::add-mask::{url}", flush=True)  # keep the URL out of the public log
        try:
            wait_up(url)
        except TimeoutError as e:
            print(e)
            return 2
        print("test app is up, gate starts", flush=True)
        code = subprocess.call([sys.executable, "-m", "modal", "run", str(ROOT / "deploy" / "modal_eval.py"),
                                "--url", url, "--candidate"])
    print("test app stopped. Gate exit code:", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
