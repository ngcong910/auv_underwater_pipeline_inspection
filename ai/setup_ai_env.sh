#!/usr/bin/env bash
# Create a Python environment for the AI tools on Linux (also works in Git Bash / MSYS2 on Windows).
#   ./ai/setup_ai_env.sh            # auto: CUDA build of PyTorch if an NVIDIA GPU is found, else CPU build
#   TORCH=cpu ./ai/setup_ai_env.sh  # force the CPU build (no GPU needed; evaluation works, training is slow)
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$REPO_ROOT/.venv}"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY=python

"$PY" -m venv "$VENV"
if [ -x "$VENV/bin/python" ]; then VPY="$VENV/bin/python"; else VPY="$VENV/Scripts/python.exe"; fi
"$VPY" -m pip install --upgrade pip

TORCH="${TORCH:-auto}"
if [ "$TORCH" = "auto" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then TORCH=cu124; else TORCH=cpu; fi
fi
echo "[setup] PyTorch build: $TORCH"
"$VPY" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$TORCH"
"$VPY" -m pip install -r "$REPO_ROOT/ai/requirements.txt"
"$VPY" -c "import torch, cv2, onnxruntime; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| opencv', cv2.__version__, '| onnxruntime', onnxruntime.__version__)"
echo "[setup] Done. Use: $VPY ai/eval_onnx_detector.py ai/models/defect_detector_v3.onnx"
