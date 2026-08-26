# Initial Zip vs Delivered Code Status

Baseline: `RectD20260429.zip`
Delivered: `delivery/dual_best_flow_package_20260520_with_tuning_diffs`

Scope: source/config/test files only; excludes `Data/`, caches, run outputs, logs, `__pycache__`, `.vscode`, notebooks, weights and images.

| Status | Count |
|---|---:|
| added | 51 |
| changed | 0 |
| removed | 2 |
| unchanged_same_path | 90 |

## Added files
- `ImageGeneration/Utils/CachedRadarDataset.py`
- `ImageGeneration/baselines/__init__.py`
- `ImageGeneration/baselines/residual_unet.py`
- `ImageGeneration/requirements_5090_gpu1.txt`
- `scripts/benchmark_end_to_end_restoration_latency.py`
- `scripts/benchmark_flow_peak_blend_end_to_end_latency.py`
- `scripts/benchmark_flow_peak_blend_latency.py`
- `scripts/benchmark_restoration_latency.py`
- `scripts/build_stft_cache.py`
- `scripts/check_mmwaveradar_dataset.py`
- `scripts/check_restoration_gate.py`
- `scripts/diagnose_peak_gate.py`
- `scripts/eval_conditional_flow_teacher.py`
- `scripts/eval_flow_hybrid_refiner.py`
- `scripts/eval_flow_peak_blend.py`
- `scripts/eval_flow_peak_blend_deploy.py`
- `scripts/eval_peak_gated_ensemble.py`
- `scripts/eval_residual_baseline.py`
- `scripts/make_dataset_split.py`
- `scripts/mmwaveradar_data.py`
- `scripts/run_flow_peak_blend_restoration.py`
- `scripts/run_realtime_restoration.py`
- `scripts/summarize_restoration_runs.py`
- `scripts/sweep_flow_peak_blend_configs.py`
- `scripts/train_conditional_flow_teacher.py`
- `scripts/train_flow_hybrid_refiner.py`
- `scripts/train_flow_hybrid_student.py`
- `scripts/train_line_gate_detector.py`
- `scripts/train_peak_aware_student.py`
- `scripts/train_peak_aware_student_curriculum.py`
- `scripts/train_residual_baseline.py`
- `scripts/verify_rectflow_5090_gpu1.py`
- `tests/test_benchmark_end_to_end_restoration_latency.py`
- `tests/test_benchmark_flow_peak_blend_end_to_end_latency.py`
- `tests/test_benchmark_flow_peak_blend_latency.py`
- `tests/test_benchmark_restoration_latency.py`
- `tests/test_check_restoration_gate.py`
- `tests/test_conditional_flow_teacher.py`
- `tests/test_dataset_split.py`
- `tests/test_diagnose_peak_gate.py`
- `tests/test_eval_flow_peak_blend.py`
- `tests/test_eval_flow_peak_blend_deploy.py`
- `tests/test_mmwaveradar_data_tools.py`
- `tests/test_paired_eval.py`
- `tests/test_peak_aware_curriculum.py`
- `tests/test_peak_aware_student.py`
- `tests/test_residual_baseline.py`
- `tests/test_run_flow_peak_blend_restoration.py`
- `tests/test_run_realtime_restoration.py`
- `tests/test_summarize_restoration_runs.py`
- `tests/test_train_flow_hybrid_student.py`

## Changed same-path files
- None

## Removed from delivered source
- `ImageGeneration/.gitignore`
- `ImageGeneration/environment.yml`
