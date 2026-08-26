#!/usr/bin/env python3
"""Run the default Flow hybrid restoration pipeline on recorded samples."""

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

from scripts.benchmark_end_to_end_restoration_latency import (
    torch_istft_from_prediction,
    torch_tensor_from_interf_time,
)
from scripts.eval_flow_peak_blend import (
    blend_predictions,
    load_flow_model,
    make_peak_gate,
    select_gate_source,
)
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization
from ImageGeneration.baselines.residual_unet import (
    apply_line_frequency_prior,
    apply_line_continuity_floor,
    attenuate_outside_frequency_prior,
    boost_line_gate_with_prior_nms,
    detector_logits_to_gate,
    line_gate_detector_features,
    make_line_gate_detector,
)
from scripts.mmwaveradar_data import get_file_names, read_numeric_csv, stack_complex_stft
from scripts.run_realtime_restoration import (
    complex_sample,
    direct_time_metrics,
    parse_sample_indices,
    save_time_plot,
)
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample-indices", default="0,100,331,520,575,595,603,802,914")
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
    parser.add_argument("--time-plot-points", type=int, default=256)
    return parser.parse_args()


def load_time_arrays(root: str | Path, *, recorded_names: bool, max_index: int) -> dict[str, np.ndarray]:
    names = get_file_names(recorded_names)
    root = Path(root)
    arrays = {key: read_numeric_csv(root / filename, limit=max_index + 1) for key, filename in names.items()}
    for key, array in arrays.items():
        if max_index >= array.shape[0]:
            raise IndexError(f"max sample index {max_index} out of range for {key}: {array.shape[0]}")
    return arrays


def load_line_gate_detector(
    checkpoint_path: str | Path | None,
    device: torch.device,
    base_channels: int | None = None,
) -> torch.nn.Module | None:
    if checkpoint_path is None:
        return None
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    channels = base_channels or int(checkpoint_args.get("base_channels", 16))
    detector_type = checkpoint_args.get("detector_type", "conv2d")
    model = make_line_gate_detector(detector_type, base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def restore_sample(
    *,
    background_model: torch.nn.Module,
    peak_model: torch.nn.Module,
    background_anchor_model: torch.nn.Module | None,
    peak_anchor_model: torch.nn.Module | None,
    interf_time: np.ndarray,
    params: StftParams,
    device: torch.device,
    background_nfe: int,
    peak_nfe: int,
    gate_mode: str,
    gate_source: str,
    freq_quantile: float,
    outer_freq_quantile: float = 0.980,
    pixel_quantile: float,
    freq_radius: int,
    blend_alpha: float,
    outer_blend_alpha: float = 1.2,
    line_gate_model: torch.nn.Module | None = None,
    line_gate_threshold: float | None = None,
    line_gate_temperature: float = 1.0,
    line_prior_min_bin: int | None = None,
    line_prior_max_bin: int | None = None,
    line_prior_nms_topk: int = 0,
    line_prior_nms_radius: int = 0,
    line_prior_nms_boost: float = 0.0,
    line_prior_outside_scale: float = 1.0,
    line_continuity_floor_ratio: float = 0.0,
    line_continuity_floor_quantile: float = 0.75,
    line_continuity_floor_source: str = "pred",
) -> tuple[np.ndarray, np.ndarray]:
    interf_tensor = torch.from_numpy(interf_time.astype(np.complex64, copy=False)).to(device)
    model_input, scale = torch_tensor_from_interf_time(interf_tensor, params)
    with torch.no_grad():
        background_anchor = make_anchor(background_anchor_model, model_input)
        peak_anchor = make_anchor(peak_anchor_model, model_input)
        background = flow_sample(background_model, background_anchor, background_nfe)
        peak = flow_sample(peak_model, peak_anchor, peak_nfe)
        if line_gate_model is None:
            source = select_gate_source(gate_source, model_input, background, peak)
            gate = make_peak_gate(
                source,
                mode=gate_mode,
                freq_quantile=freq_quantile,
                outer_freq_quantile=outer_freq_quantile,
                pixel_quantile=pixel_quantile,
                freq_radius=freq_radius,
                outer_alpha_ratio=outer_blend_alpha / blend_alpha,
            )
        else:
            logits = line_gate_model(line_gate_detector_features(model_input, background, peak))
            gate = detector_logits_to_gate(
                logits,
                width=model_input.shape[-1],
                threshold=line_gate_threshold,
                temperature=line_gate_temperature,
            )
        gate = apply_line_frequency_prior(
            gate,
            min_bin=line_prior_min_bin,
            max_bin=line_prior_max_bin,
        )
        gate = boost_line_gate_with_prior_nms(
            gate,
            topk=line_prior_nms_topk,
            radius=line_prior_nms_radius,
            boost=line_prior_nms_boost,
            min_bin=line_prior_min_bin,
            max_bin=line_prior_max_bin,
        )
        pred = blend_predictions(background, peak, gate, blend_alpha)
        if line_continuity_floor_ratio > 0.0:
            reference = peak if line_continuity_floor_source == "peak" else pred
            pred = apply_line_continuity_floor(
                pred,
                reference,
                gate,
                floor_ratio=line_continuity_floor_ratio,
                quantile=line_continuity_floor_quantile,
            )
        pred = attenuate_outside_frequency_prior(
            pred,
            min_bin=line_prior_min_bin,
            max_bin=line_prior_max_bin,
            outside_scale=line_prior_outside_scale,
        )
    restored_time = torch_istft_from_prediction(pred, scale, params, length=interf_time.shape[-1])
    pred_stft = pred.detach().cpu().numpy()[0].astype(np.float64, copy=False) * float(scale.detach().cpu())
    return pred_stft, restored_time.detach().cpu().numpy()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    samples_dir = out_dir / "samples"
    figures_dir = out_dir / "figures"
    samples_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    params = StftParams()
    device = torch.device(args.device)
    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
    line_gate_model = load_line_gate_detector(args.line_gate_checkpoint, device, args.line_gate_base_channels)
    sample_indices = parse_sample_indices(args.sample_indices)
    arrays = load_time_arrays(args.data_root, recorded_names=args.recorded_names, max_index=max(sample_indices))

    all_metrics: list[dict[str, float]] = []
    sample_records: list[dict[str, Any]] = []
    with (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for sample_index in sample_indices:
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
                title=f"sample {sample_index} Flow hybrid STFT restoration",
            )
            save_time_plot(
                time_figure,
                interf_time=interf_time,
                restored_time=restored_time,
                raw_time=raw_time,
                title=f"sample {sample_index} Flow hybrid time restoration",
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
        "sample_indices": sample_indices,
        "stft_params": asdict(params),
        "metrics": aggregate(all_metrics),
        "samples": sample_records,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
