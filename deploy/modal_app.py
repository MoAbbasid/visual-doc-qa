"""Run the API service and the model service in one L40S container on Modal.

Start (from the repo folder):  modal serve deploy/modal_app.py   -> prints a public HTTPS URL; Ctrl-C stops it.
Deploy:  modal deploy deploy/modal_app.py   -> a fixed URL. No container runs until a request comes (scale to zero).
After the last request, the container stays on for 10 min, then stops. CD runs the gate first (deploy/release.py).
Needs: `modal setup` done, and a Modal secret named "vdqa" with VDQA_API_KEY (and VDQA_UI_PASSWORD for /ui).
Model weights stay on the Modal volume "vdqa-hf". The built-in collections are saved on the Modal volume "vdqa-data"
after the first start (a snapshot), and each later start copies them back. Uploads, the answer cache and jobs are on
the container disk, so they are lost at each stop.
Rebuild the built-ins:  VDQA_REBUILD_BUILTINS=1 modal serve deploy/modal_app.py
(the switch stays on until this modal serve stops: each cold start rebuilds, so start again without it)
(or delete a snapshot:  modal volume rm vdqa-data /who-sitreps -r)."""
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
EVIE_FORK_COMMIT = "70b8a2be14de7285970a05ac0f670f768abad966"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "transformers==5.13.1", "peft>=0.19,<0.20", "accelerate>=1.1", "colpali-engine==0.3.18",
        "docling==2.150.0", "psutil", "pymupdf>=1.24", "fastapi>=0.115", "uvicorn>=0.30", "httpx>=0.27",
        "numpy>=1.26", "pillow>=10", "python-multipart>=0.0.9", "gradio>=6,<7", "weave==0.54.1",
    )
    .run_commands(
        "pip uninstall -y torchao || true",
        f"git clone -q https://github.com/Tencent/EVIE.git /opt/EVIE && git -C /opt/EVIE checkout -q {EVIE_FORK_COMMIT}",
    )
    .env({"PYTHONPATH": "/opt/vdqa/src", "EVIE_DIR": "/opt/EVIE", "HF_HOME": "/hf",
          "VDQA_API_HOST": "0.0.0.0", "VDQA_DATA_DIR": "/root/vdqa-data", "VDQA_SNAPSHOT_DIR": "/vdqa-snapshots",
          "TOKENIZERS_PARALLELISM": "false", "WANDB_ERROR_REPORTING": "false", "WEAVE_PRINT_CALL_LINK": "false",
          "WEAVE_IMPLICITLY_PATCH_INTEGRATIONS": "false"})
    .add_local_dir(ROOT / "src", "/opt/vdqa/src")
)

app = modal.App("vdqa", image=image)
hf = modal.Volume.from_name("vdqa-hf", create_if_missing=True)
snapshots = modal.Volume.from_name("vdqa-data", create_if_missing=True, version=2)
rebuild = modal.Secret.from_dict({"VDQA_REBUILD_BUILTINS": os.environ.get("VDQA_REBUILD_BUILTINS", "0")})  # read on the Mac


@app.function(gpu="L40S", cpu=4, memory=32768, volumes={"/hf": hf, "/vdqa-snapshots": snapshots},
              secrets=[modal.Secret.from_name("vdqa"), rebuild],
              timeout=3 * 3600, scaledown_window=10 * 60, max_containers=1)
@modal.concurrent(max_inputs=100)
@modal.web_server(port=8000, startup_timeout=120, label="docqa")  # URL: https://<workspace>--docqa.<region>.modal.run
def serve():
    subprocess.Popen([sys.executable, "-m", "vdqa.modelserver"], env=os.environ.copy())
    subprocess.Popen([sys.executable, "-m", "vdqa.api"], env=os.environ.copy())
