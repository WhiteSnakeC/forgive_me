#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${PACKAGE_ROOT}/shared_framework}"
VENV_PATH="${VENV_PATH:-${PACKAGE_ROOT}/.venv_rectflow5090}"
PY311="${PY311:-python3.11}"

rm -rf "${VENV_PATH}"
uv venv --python "${PY311}" "${VENV_PATH}"

uv pip install --python "${VENV_PATH}/bin/python" --upgrade pip setuptools wheel
uv pip install --python "${VENV_PATH}/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128
uv pip install --python "${VENV_PATH}/bin/python" \
  -r "${PROJECT_ROOT}/ImageGeneration/requirements_5090_gpu1.txt"

export PATH="${VENV_PATH}/bin:${PATH}"

CUDA_VISIBLE_DEVICES=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TORCH_CUDA_ARCH_LIST=12.0 \
"${VENV_PATH}/bin/python" "${PROJECT_ROOT}/scripts/verify_rectflow_5090_gpu1.py"

cat <<'EOF'

Use this environment with GPU1 only:

  source "${VENV_PATH}/bin/activate"
  export CUDA_VISIBLE_DEVICES=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TORCH_CUDA_ARCH_LIST=12.0

Run verification:

  CUDA_VISIBLE_DEVICES=1 "${VENV_PATH}/bin/python" "${PROJECT_ROOT}/scripts/verify_rectflow_5090_gpu1.py"

EOF
