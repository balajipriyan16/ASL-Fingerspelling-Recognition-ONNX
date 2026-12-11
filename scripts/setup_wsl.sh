#!/usr/bin/env bash
set -euo pipefail

# WSL2 Ubuntu training environment setup script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv-train"
export PATH="${HOME}/.local/bin:${PATH}"

echo "[1/5] Ensuring uv and Python 3.12 are available in WSL2..."
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv in WSL2..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

uv python install 3.12

echo "[2/5] Creating Python 3.12 training virtual environment at ${VENV_DIR}..."
uv venv "${VENV_DIR}" --python 3.12 --clear
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "[3/5] Installing PyTorch and training dependencies..."
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected in WSL2:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    echo "Installing PyTorch CUDA 12.8 wheels (supports RTX 50-series Blackwell sm_120)..."
    uv pip install --python "${VENV_DIR}/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch
else
    echo "No NVIDIA GPU detected in WSL2; installing CPU PyTorch fallback..."
    uv pip install --python "${VENV_DIR}/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
fi

uv pip install --python "${VENV_DIR}/bin/python" -r "${REPO_ROOT}/requirements-training.txt" pytest

echo "[4/5] Verifying PyTorch, CUDA, ONNX, and PyArrow..."
"${VENV_DIR}/bin/python" - <<'PY'
import torch
import onnx
import onnxruntime as ort
import pyarrow
print("Python:", __import__("sys").version.split()[0])
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
    # Verify actual tensor op on GPU (catches unsupported sm_arch early)
    x = torch.randn(4, 4, device="cuda")
    _ = (x @ x).cpu()
    print("CUDA kernel execution: OK")
print("ONNX:", onnx.__version__)
print("ONNX Runtime providers:", ort.get_available_providers())
print("PyArrow:", pyarrow.__version__)
PY

echo "[5/5] Running PyTorch + ONNX parity model tests..."
"${VENV_DIR}/bin/python" -m pytest tests/model/test_models_and_onnx.py

echo "WSL2 training environment ready. Activate with: source ${VENV_DIR}/bin/activate"
