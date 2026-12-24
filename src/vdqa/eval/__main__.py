"""vdqa-eval gate --url URL [--accept]: run the gate set against a running service.
Exit code 0 = pass, 1 = block, 2 = the gate cannot run."""
import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from vdqa.eval.gate import ACCEPTED, GateError, gate_run


def print_verdict(out: dict) -> None:
    print("\n" + json.dumps(out["summary"], indent=1))
    print("PASS" if out["passed"] else "BLOCK", *[f"\n- {r}" for r in out["reasons"]])
    if out["wandb_url"]:
        print("W&B run:", out["wandb_url"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vdqa-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="run the gate set against a running service")
    g.add_argument("--url", required=True)
    g.add_argument("--key", default=os.environ.get("VDQA_API_KEY"))
    g.add_argument("--accepted-file", type=Path, default=ACCEPTED)
    g.add_argument("--accept", action="store_true", help="a passing run becomes the accepted run")
    g.add_argument("--gpu-usd-per-h", type=float, default=1.99)
    g.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args(argv)
    if not a.key:
        print("set VDQA_API_KEY or pass --key", file=sys.stderr)
        return 2
    accepted = json.loads(a.accepted_file.read_text()) if a.accepted_file.exists() else None
    with httpx.Client(base_url=a.url.rstrip("/"), headers={"X-API-Key": a.key}, timeout=60) as http:
        try:
            out = gate_run(http, accepted, a.accept, a.gpu_usd_per_h, use_wandb=not a.no_wandb)
        except (GateError, httpx.HTTPError) as e:
            print(f"the gate cannot run: {e}", file=sys.stderr)
            return 2
    print_verdict(out)
    if out["record"]:
        a.accepted_file.write_text(json.dumps(out["record"], indent=1) + "\n")
        print("accepted run written to", a.accepted_file)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
