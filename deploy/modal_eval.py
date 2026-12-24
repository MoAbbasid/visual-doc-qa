"""Run the gate set on a small Modal CPU container, against the running service.

Gate run (from the repo folder, while `modal serve deploy/modal_app.py` runs):
    modal run deploy/modal_eval.py --url https://...modal.run [--accept | --candidate]
Exit code 0 = pass, 1 = block, 2 = the gate cannot run. With --accept, a passing run writes eval/accepted.json here.
--candidate (CD) writes the same file, but the W&B run gets the tag "candidate": it is the baseline only if you commit it.
W&B check (no GPU):
    modal run deploy/modal_eval.py::check
Needs the Modal secret "vdqa" with VDQA_API_KEY, WANDB_API_KEY, WANDB_ENTITY and VDQA_TRACE_PROJECT.
The vdqa imports stay inside the functions, so the Mac needs only modal."""
import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
ACCEPTED = ROOT / "eval" / "accepted.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("httpx>=0.27", "wandb==0.32.0", "weave==0.54.1")
    .env({"PYTHONPATH": "/opt/vdqa/src", "WANDB_ERROR_REPORTING": "false", "WEAVE_PRINT_CALL_LINK": "false",
          "WEAVE_IMPLICITLY_PATCH_INTEGRATIONS": "false", "WANDB_SILENT": "true"})
    .add_local_dir(ROOT / "src", "/opt/vdqa/src")
    .add_local_dir(ROOT / "eval", "/opt/vdqa/eval")
    .add_local_dir(ROOT / "data", "/opt/vdqa/data")
)
app = modal.App("vdqa-eval", image=image)
secret = modal.Secret.from_name("vdqa")


@app.function(cpu=1.0, memory=1024, timeout=3600, secrets=[secret])
def gate(url: str, accepted: dict | None, accept: bool, gpu_usd_per_h: float, accept_tag: str = "accepted") -> dict:
    import httpx

    from vdqa.eval.gate import GateError, gate_run, summary_markdown

    headers = {"X-API-Key": os.environ["VDQA_API_KEY"]}
    with httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=60) as http:
        try:
            out = gate_run(http, accepted, accept, gpu_usd_per_h, accept_tag=accept_tag)
        except (GateError, httpx.HTTPError) as e:
            return {"error": f"{type(e).__name__}: {e}"}
    out.pop("rows")
    out["markdown"] = summary_markdown(out, accepted)
    return out


@app.function(cpu=1.0, memory=1024, timeout=600, secrets=[secret])
def check() -> dict:
    """One Weave trace and one W&B run, to check the key and the two projects before a GPU run."""
    from vdqa import tracing
    from vdqa.eval import wandb_log

    if not tracing.configure() or not tracing.wait_ready(120):
        raise SystemExit("Weave did not start: check WANDB_API_KEY, WANDB_ENTITY and VDQA_TRACE_PROJECT")
    with tracing.trace("check", {"source": "modal_eval.check"}, {"question": "is tracing on?"}) as t:
        for i in (1, 2):
            with tracing.span("check_step", step=i) as sp:
                sp.set(seconds=0.0)
        t.output("yes")
    tracing.flush()
    weave_url = t.call.ui_url if t.call is not None else None
    print("Weave trace:", weave_url)

    run = wandb_log._init(project=os.environ.get("WANDB_PROJECT", wandb_log.PROJECT),
                          entity=os.environ.get("WANDB_ENTITY") or None, job_type="check", tags=["check"])
    import wandb

    run.log({"questions": wandb.Table(columns=["qid", "correct"], data=[["check", 1]])})
    wandb_url = run.url
    run.finish()
    print("W&B run:", wandb_url, "(delete it after the check)")
    return {"weave": weave_url, "wandb": wandb_url}


def _step_summary(text: str) -> None:
    """Show the result on the GitHub Actions run page (the variable is set only there)."""
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as f:
            f.write(text)


@app.local_entrypoint()
def main(url: str = "", accept: bool = False, candidate: bool = False, gpu_usd_per_h: float = 1.99):
    if not url:
        sys.exit("pass --url with the service URL")
    accepted = json.loads(ACCEPTED.read_text()) if ACCEPTED.exists() else None
    try:
        out = gate.remote(url, accepted, accept or candidate, gpu_usd_per_h, "candidate" if candidate else "accepted")
    except Exception as e:
        out = {"error": f"{type(e).__name__}: {e}"}
    if "error" in out:
        print("the gate cannot run:", out["error"])
        _step_summary("### Gate: cannot run\n\nSee the job log.\n")
        sys.exit(2)
    _step_summary(out["markdown"])
    print(json.dumps(out["summary"], indent=1))
    print("PASS" if out["passed"] else "BLOCK", *[f"\n- {r}" for r in out["reasons"]])
    print("W&B run:", out["wandb_url"])
    if out["record"]:
        ACCEPTED.write_text(json.dumps(out["record"], indent=1) + "\n")
        print("candidate" if candidate else "accepted", "run written to", ACCEPTED)
    sys.exit(0 if out["passed"] else 1)
