"""Log one gate run to the public W&B project: the metrics, and one table row for each question."""
import logging
import os
from dataclasses import asdict

log = logging.getLogger("vdqa.eval")
PROJECT = "visual-doc-qa-evals"


def _init(**kwargs):
    import wandb

    return wandb.init(**kwargs)


def _cell(v):
    """Lists become text. None stays None, so a column keeps one type (wandb.Table refuses mixed types)."""
    return ", ".join(map(str, v)) if isinstance(v, list) else v


def log_gate(rows, summary: dict, passed: bool, reasons: list[str], gate_name: str, accepted: bool,
             gpu_usd_per_h: float | None = None, accept_tag: str = "accepted") -> str | None:
    """The W&B run URL, or None if logging failed. A failure never changes the gate result.
    accept_tag: "accepted" for a run that becomes the baseline, "candidate" for a CD run that only offers itself."""
    try:
        tags = ["gate", "pass" if passed else "block"] + ([accept_tag] if accepted else [])
        config = {"gate_set": gate_name, "pipeline_version": summary.get("pipeline_version"),
                  "gpu_usd_per_h": gpu_usd_per_h}
        run = _init(project=os.environ.get("WANDB_PROJECT", PROJECT), entity=os.environ.get("WANDB_ENTITY") or None,
                    job_type="gate", tags=tags, config=config)
        import wandb

        columns = list(asdict(rows[0])) if rows else []
        numbers = {k: v for k, v in summary.items() if isinstance(v, int | float)}
        table = wandb.Table(columns=columns, data=[[_cell(v) for v in asdict(r).values()] for r in rows])
        run.log({"questions": table, **numbers})  # in the history, so the run page charts have a point
        run.summary.update({k: v for k, v in summary.items() if v is not None})
        run.summary.update({"passed": passed, "reasons": "; ".join(reasons)})
        url = run.url
        run.finish()
        return url
    except Exception as e:
        log.warning("W&B logging failed, so this gate run has no W&B run: %s: %s", type(e).__name__, e)
        return None
