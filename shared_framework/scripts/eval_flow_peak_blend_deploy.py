#!/usr/bin/env python3
"""Evaluate Flow peak-blend restoration on the deployable input-only path."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization
from scripts.mmwaveradar_data import get_file_names, read_numeric_csv, stack_complex_stft
from scripts.run_flow_peak_blend_restoration import restore_sample
from scripts.run_flow_peak_blend_restoration import load_line_gate_detector
from scripts.run_realtime_restoration import complex_sample, direct_time_metrics, parse_sample_indices, save_time_plot
from scripts.train_conditional_flow_teacher import load_anchor_model
from scripts.eval_flow_peak_blend import load_flow_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample-indices", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--background-nfe", type=int, default=4)
    parser.add_argument("--peak-nfe", type=int, default=2)
    parser.add_argument("--gate-mode", choices=("line", "pixel", "hybrid", "banded-line"), default="banded-line")
    parser.add_argument("--gate-source", choices=("interf", "background", "peak", "difference"), default="difference")
    parser.add_argument("--freq-quantile", type=float, default=0.985)
    parser.add_argument("--outer-freq-quantile", type=float, default=0.980)
    parser.add_argument("--pixel-quantile", type=float, default=0.995)
    parser.add_argument("--freq-radius", type=int, default=0)
    parser.add_argument("--blend-alpha", type=float, default=1.25)
    parser.add_argument("--outer-blend-alpha", type=float, default=1.2)
    parser.add_argument("--line-gate-checkpoint", default=None)
    parser.add_argument("--line-gate-base-channels", type=int, default=None)
    parser.add_argument("--line-gate-threshold", type=float, default=None)
    parser.add_argument("--line-gate-temperature", type=float, default=1.0)
    parser.add_argument("--line-prior-min-bin", type=int, default=None)
    parser.add_argument("--line-prior-max-bin", type=int, default=None)
    parser.add_argument("--line-prior-nms-topk", type=int, default=0)
    parser.add_argument("--line-prior-nms-radius", type=int, default=0)
    parser.add_argument("--line-prior-nms-boost", type=float, default=0.0)
    parser.add_argument("--line-prior-outside-scale", type=float, default=1.0)
    parser.add_argument("--line-continuity-floor-ratio", type=float, default=0.0)
    parser.add_argument("--line-continuity-floor-quantile", type=float, default=0.75)
    parser.add_argument("--line-continuity-floor-source", choices=("pred", "peak"), default="pred")
    parser.add_argument("--save-first", type=int, default=0)
    parser.add_argument("--time-plot-points", type=int, default=256)
    return parser.parse_args()


def load_all_time_arrays(root: str | Path, *, recorded_names: bool) -> dict[str, np.ndarray]:
    names = get_file_names(recorded_names)
    root = Path(root)
    arrays = {key: read_numeric_csv(root / filename) for key, filename in names.items()}
    row_counts = {array.shape[0] for array in arrays.values()}
    if len(row_counts) != 1:
        raise ValueError(f"mismatched row counts: { {key: value.shape for key, value in arrays.items()} }")
    return arrays


def select_indices(arrays: dict[str, np.ndarray], sample_indices: str | None, limit: int | None) -> list[int]:
    count = next(iter(arrays.values())).shape[0]
    if sample_indices:
        indices = parse_sample_indices(sample_indices)
    else:
        indices = list(range(count))
    if limit is not None:
        indices = indices[:limit]
    if any(index >= count for index in indices):
        raise IndexError(f"sample index out of range for count {count}: {indices}")
    return indices


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    samples_dir = out_dir / "samples"
    if args.save_first > 0:
        figures_dir.mkdir(parents=True, exist_ok=True)
        samples_dir.mkdir(parents=True, exist_ok=True)

    params = StftParams()
    device = torch.device(args.device)
    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
    line_gate_model = load_line_gate_detector(args.line_gate_checkpoint, device, args.line_gate_base_channels)
    arrays = load_all_time_arrays(args.data_root, recorded_names=args.recorded_names)
    indices = select_indices(arrays, args.sample_indices, args.limit)

    all_metrics: list[dict[str, float]] = []
    sample_records: list[dict[str, Any]] = []
    with (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for output_index, sample_index in enumerate(indices):
            interf_time = complex_sample(arrays, "interf", sample_index)
            raw_time = complex_sample(arrays, "raw", sample_index)
            pred_stft, restored_time = restore_sample(
                background_model=background_model,
                peak_model=peak_model,
                background_anchor_model=background_anchor_model,
                peak_anchor_model=peak_anchor_model,
                line_gate_model=line_gate_model,
                interf_time=interf_time,
                params=params,
                device=device,
                background_nfe=args.background_nfe,
                peak_nfe=args.peak_nfe,
                gate_mode=args.gate_mode,
                gate_source=args.gate_source,
                freq_quantile=args.freq_quantile,
                outer_freq_quantile=args.outer_freq_quantile,
                pixel_quantile=args.pixel_quantile,
                freq_radius=args.freq_radius,
                blend_alpha=args.blend_alpha,
                outer_blend_alpha=args.outer_blend_alpha,
                line_gate_threshold=args.line_gate_threshold,
                line_gate_temperature=args.line_gate_temperature,
                line_prior_min_bin=args.line_prior_min_bin,
                line_prior_max_bin=args.line_prior_max_bin,
                line_prior_nms_topk=args.line_prior_nms_topk,
                line_prior_nms_radius=args.line_prior_nms_radius,
                line_prior_nms_boost=args.line_prior_nms_boost,
                line_prior_outside_scale=args.line_prior_outside_scale,
                line_continuity_floor_ratio=args.line_continuity_floor_ratio,
                line_continuity_floor_quantile=args.line_continuity_floor_quantile,
                line_continuity_floor_source=args.line_continuity_floor_source,
            )
            interf_stft = stack_complex_stft(interf_time, params)
            raw_stft = stack_complex_stft(raw_time, params)
            metrics = complex_metrics(pred_stft, raw_stft, interf_stft, params)
            metrics.update(direct_time_metrics(restored_time, raw_time, interf_time))
            metrics["sample_index"] = float(sample_index)
            all_metrics.append(metrics)
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            if output_index < args.save_first:
                npz_path = samples_dir / f"sample_{sample_index:04d}.npz"
                np.savez_compressed(
                    npz_path,
                    interf_time=interf_time,
                    restored_time=restored_time,
                    raw_time=raw_time,
                    interf_stft=interf_stft,
                    pred_stft=pred_stft,
                    raw_stft=raw_stft,
                )
                stft_figure = figures_dir / f"sample_{sample_index:04d}_stft.png"
                time_figure = figures_dir / f"sample_{sample_index:04d}_time.png"
                save_visualization(
                    stft_figure,
                    interf=interf_stft,
                    pred=pred_stft,
                    raw=raw_stft,
                    title=f"deploy sample {sample_index} Flow hybrid STFT restoration",
                )
                save_time_plot(
                    time_figure,
                    interf_time=interf_time,
                    restored_time=restored_time,
                    raw_time=raw_time,
                    title=f"deploy sample {sample_index} Flow hybrid time restoration",
                    max_points=args.time_plot_points,
                )
                sample_records.append(
                    {
                        "sample_index": sample_index,
                        "sample_npz": str(npz_path),
                        "stft_figure": str(stft_figure),
                        "time_figure": str(time_figure),
                        "metrics": metrics,
                    }
                )

    summary: dict[str, Any] = {
        "data_root": args.data_root,
        "recorded_names": args.recorded_names,
        "background_checkpoint": args.background_checkpoint,
        "background_anchor_checkpoint": args.background_anchor_checkpoint,
        "peak_checkpoint": args.peak_checkpoint,
        "peak_anchor_checkpoint": args.peak_anchor_checkpoint,
        "background_nfe": args.background_nfe,
        "peak_nfe": args.peak_nfe,
        "gate_mode": args.gate_mode,
        "gate_source": args.gate_source,
        "freq_quantile": args.freq_quantile,
        "outer_freq_quantile": args.outer_freq_quantile,
        "pixel_quantile": args.pixel_quantile,
        "freq_radius": args.freq_radius,
        "blend_alpha": args.blend_alpha,
        "outer_blend_alpha": args.outer_blend_alpha,
        "line_gate_checkpoint": args.line_gate_checkpoint,
        "line_gate_threshold": args.line_gate_threshold,
        "line_gate_temperature": args.line_gate_temperature,
        "line_prior_min_bin": args.line_prior_min_bin,
        "line_prior_max_bin": args.line_prior_max_bin,
        "line_prior_nms_topk": args.line_prior_nms_topk,
        "line_prior_nms_radius": args.line_prior_nms_radius,
        "line_prior_nms_boost": args.line_prior_nms_boost,
        "line_prior_outside_scale": args.line_prior_outside_scale,
        "line_continuity_floor_ratio": args.line_continuity_floor_ratio,
        "line_continuity_floor_quantile": args.line_continuity_floor_quantile,
        "line_continuity_floor_source": args.line_continuity_floor_source,
        "device": str(device),
        "transform_backend": "torch",
        "scale": "input_only_interf_stft_max",
        "count": len(all_metrics),
        "sample_indices": indices,
        "stft_params": asdict(params),
        "metrics": aggregate(all_metrics),
        "saved_samples": sample_records,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
