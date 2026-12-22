#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
EVIE_DIR="${EVIE_DIR:-$HOME/EVIE}"
pip install -e ".[api,model]"
pip uninstall -y torchao || true
if [ ! -d "$EVIE_DIR/.git" ]; then
  git clone -q https://github.com/Tencent/EVIE.git "$EVIE_DIR"
fi
git -C "$EVIE_DIR" checkout -q 70b8a2be14de7285970a05ac0f670f768abad966
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
