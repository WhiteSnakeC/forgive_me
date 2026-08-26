#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-rectflow5090}"
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${PACKAGE_ROOT}/shared_framework}"
IMAGEGEN_ROOT="${PROJECT_ROOT}/ImageGeneration"

conda env remove -n "${ENV_NAME}" -y || true
conda create -n "${ENV_NAME}" -y \
  --override-channels -c defaults \
  python=3.11 pip setuptools wheel git

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip setuptools wheel
conda run -n "${ENV_NAME}" python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128
conda run -n "${ENV_NAME}" python -m pip install \
  -r "${IMAGEGEN_ROOT}/requirements_5090_gpu1.txt"

CUDA_VISIBLE_DEVICES=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TORCH_CUDA_ARCH_LIST=12.0 \
conda run -n "${ENV_NAME}" python "${PROJECT_ROOT}/scripts/verify_rectflow_5090_gpu1.py"

cat <<'EOF'

Use this environment with GPU1 only:

  conda activate rectflow5090
  export CUDA_VISIBLE_DEVICES=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TORCH_CUDA_ARCH_LIST=12.0

Run verification:

  CUDA_VISIBLE_DEVICES=1 conda run -n rectflow5090 python "${PROJECT_ROOT}/scripts/verify_rectflow_5090_gpu1.py"

EOF
