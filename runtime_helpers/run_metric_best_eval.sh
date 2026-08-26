#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/runtime_helpers/extract_weight_bundles.py" --root "$ROOT" >/dev/null
cd "$ROOT"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONPATH=shared_framework python shared_framework/scripts/eval_flow_hybrid_refiner.py \
  --cache "${CACHE_ROOT:-../../ImageGeneration/cache/test_recorded}" \
  --checkpoint 02_metric_best_comcnn_aligned_refiner/checkpoints/refiner_first100_time_clean_b16_best.pt \
  --out "${OUT_DIR:-/tmp/refiner_metric_best_eval}" \
  --device cuda --batch-size 8 "$@"
