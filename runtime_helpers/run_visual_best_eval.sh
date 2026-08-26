#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/runtime_helpers/extract_weight_bundles.py" --root "$ROOT" >/dev/null
cd "$ROOT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONPATH=shared_framework python shared_framework/scripts/eval_flow_peak_blend_deploy.py \
  --data-root "${DATA_ROOT:-../../ImageGeneration/Data/Test}" \
  --recorded-names \
  --background-checkpoint shared_framework/ImageGeneration/runs/flow_qr_b32_seed20260502_nfe2_e12/best.pt \
  --background-anchor-checkpoint shared_framework/ImageGeneration/runs/residual_weighted_b16_e5/best.pt \
  --peak-checkpoint shared_framework/ImageGeneration/runs/flow_qr_interf_b32_seed20260502_nfe2_e12/best.pt \
  --line-gate-checkpoint shared_framework/ImageGeneration/runs/line_gate_detector_b8_seed20260510_e8/best.pt \
  --device cuda --background-nfe 4 --peak-nfe 2 \
  --gate-mode banded-line --gate-source difference \
  --freq-quantile 0.985 --outer-freq-quantile 0.98 --pixel-quantile 0.995 \
  --blend-alpha 1.25 --outer-blend-alpha 1.2 \
  --line-continuity-floor-ratio 0.5 \
  --line-continuity-floor-quantile 0.75 \
  --line-continuity-floor-source pred \
  "$@"
