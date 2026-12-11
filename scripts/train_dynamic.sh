#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
if [[ -f ".venv-train/bin/activate" ]]; then
    source .venv-train/bin/activate
fi
python -m training.dynamic_model.train_dynamic --config training/configs/dynamic_train.yaml "$@"
