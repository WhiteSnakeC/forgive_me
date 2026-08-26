#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python -m py_compile \
  shared_framework/scripts/train_flow_hybrid_refiner.py \
  shared_framework/scripts/eval_flow_hybrid_refiner.py \
  shared_framework/scripts/eval_flow_peak_blend_deploy.py \
  shared_framework/scripts/benchmark_flow_peak_blend_end_to_end_latency.py
python - <<'PY'
from pathlib import Path
import json
root=Path('.')
for p in [
 '01_visual_best_realtime_flow_hybrid/metrics/full_test_recorded_summary.json',
 '02_metric_best_comcnn_aligned_refiner/metrics/comcnn_metric_comparison_20260510.json',
 'references/comcnn_and_traditional/reference_inventory.json',
]:
    json.loads((root/p).read_text())
html=(root/'docs/效果展示_内嵌图片报告.html').read_text(encoding='utf-8')
assert html.count('data:image/') >= 20
print('package verification ok')
PY
