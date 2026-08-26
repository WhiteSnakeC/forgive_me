#!/usr/bin/env python3
"""Benchmark CUDA STFT -> two-Flow blend -> CUDA ISTFT latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_end_to_end_restoration_latency import (
    load_interf_time_sample,
    prefixed_stats,
    torch_istft_from_prediction,
    torch_tensor_from_interf_time,
)
from scripts.benchmark_restoration_latency import latency_stats_ms, synchronize
from scripts.eval_flow_peak_blend import (
    blend_predictions,
    load_line_gate_model,
    load_flow_model,
    make_peak_gate,
    select_gate_source,
)
from scripts.eval_residual_baseline import StftParams
from ImageGeneration.baselines.residual_unet import (
    apply_line_frequency_prior,
    apply_line_continuity_floor,
    attenuate_outside_frequency_prior,
    boost_line_gate_with_prior_nms,
    detector_logits_to_gate,
    line_gate_detector_features,
)
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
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
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def flow_blend_predict(
    interf: torch.Tensor,
    *,
    background_model: torch.nn.Module,
    peak_model: torch.nn.Module,
    background_anchor_model: torch.nn.Module | None,
    peak_anchor_model: torch.nn.Module | None,
    line_gate_model: torch.nn.Module | None = None,
    background_nfe: int,
    peak_nfe: int,
    gate_mode: str,
    gate_source: str,
    freq_quantile: float,
    outer_freq_quantile: float = 0.980,
    pixel_quantile: float,
    freq_radius: int,
    blend_alpha: float,
    outer_blend_alpha: float = 1.0,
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
) -> torch.Tensor:
    background_anchor = make_anchor(background_anchor_model, interf)
    peak_anchor = make_anchor(peak_anchor_model, interf)
    background = flow_sample(background_model, background_anchor, background_nfe)
    peak = flow_sample(peak_model, peak_anchor, peak_nfe)
    if line_gate_model is None:
        source = select_gate_source(gate_source, interf, background, peak)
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
        logits = line_gate_model(line_gate_detector_features(interf, background, peak))
        gate = detector_logits_to_gate(
            logits,
            width=interf.shape[-1],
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
    return pred


def benchmark_end_to_end(
    interf_time: torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
    background_model: torch.nn.Module,
    peak_model: torch.nn.Module,
    background_anchor_model: torch.nn.Module | None,
    peak_anchor_model: torch.nn.Module | None,
    line_gate_model: torch.nn.Module | None,
    background_nfe: int,
    peak_nfe: int,
    gate_mode: str,
    gate_source: str,
    freq_quantile: float,
    outer_freq_quantile: float,
    pixel_quantile: float,
    freq_radius: int,
    blend_alpha: float,
    outer_blend_alpha: float,
    line_gate_threshold: float | None,
    line_gate_temperature: float,
    line_prior_min_bin: int | None,
    line_prior_max_bin: int | None,
    line_prior_nms_topk: int,
    line_prior_nms_radius: int,
    line_prior_nms_boost: float,
    line_prior_outside_scale: float,
    line_continuity_floor_ratio: float,
    line_continuity_floor_quantile: float,
    line_continuity_floor_source: str,
    warmup: int,
    iters: int,
) -> dict[str, float | int | str]:
    timings: dict[str, list[float]] = {"total": [], "preprocess": [], "model": [], "postprocess": []}

    def restore_once(record: bool) -> None:
        start = time.perf_counter()
        interf_tensor, scale = torch_tensor_from_interf_time(interf_time, params)
        synchronize(device)
        after_preprocess = time.perf_counter()
        with torch.no_grad():
            pred = flow_blend_predict(
                interf_tensor,
                background_model=background_model,
                peak_model=peak_model,
                background_anchor_model=background_anchor_model,
                peak_anchor_model=peak_anchor_model,
                line_gate_model=line_gate_model,
                background_nfe=background_nfe,
                peak_nfe=peak_nfe,
                gate_mode=gate_mode,
                gate_source=gate_source,
                freq_quantile=freq_quantile,
                outer_freq_quantile=outer_freq_quantile,
                pixel_quantile=pixel_quantile,
                freq_radius=freq_radius,
                blend_alpha=blend_alpha,
                outer_blend_alpha=outer_blend_alpha,
                line_gate_threshold=line_gate_threshold,
                line_gate_temperature=line_gate_temperature,
                line_prior_min_bin=line_prior_min_bin,
                line_prior_max_bin=line_prior_max_bin,
                line_prior_nms_topk=line_prior_nms_topk,
                line_prior_nms_radius=line_prior_nms_radius,
                line_prior_nms_boost=line_prior_nms_boost,
                line_prior_outside_scale=line_prior_outside_scale,
                line_continuity_floor_ratio=line_continuity_floor_ratio,
                line_continuity_floor_quantile=line_continuity_floor_quantile,
                line_continuity_floor_source=line_continuity_floor_source,
            )
            synchronize(device)
        after_model = time.perf_counter()
        torch_istft_from_prediction(pred, scale, params, length=int(interf_time.shape[-1]))
        synchronize(device)
        after_postprocess = time.perf_counter()
        if record:
            timings["preprocess"].append((after_preprocess - start) * 1000.0)
            timings["model"].append((after_model - after_preprocess) * 1000.0)
            timings["postprocess"].append((after_postprocess - after_model) * 1000.0)
            timings["total"].append((after_postprocess - start) * 1000.0)

    for _ in range(warmup):
        restore_once(record=False)
    for _ in range(iters):
        restore_once(record=True)
    stats: dict[str, float | int | str] = latency_stats_ms(timings["total"])
    stats.update(prefixed_stats("preprocess", timings["preprocess"]))
    stats.update(prefixed_stats("model", timings["model"]))
    stats.update(prefixed_stats("postprocess", timings["postprocess"]))
    stats.update(
        {
            "warmup": warmup,
            "iters": iters,
            "batch_size": 1,
            "device": str(device),
            "scope": "preloaded_time_sample_cuda_stft_flow_blend_istft",
            "transform_backend": "torch",
        }
    )
    return stats


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    params = StftParams()
    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
    line_gate_model = load_line_gate_model(args.line_gate_checkpoint, device, args.line_gate_base_channels)
    interf_time_np = load_interf_time_sample(
        args.data_root,
        recorded_names=args.recorded_names,
        sample_index=args.sample_index,
    )
    interf_time = torch.from_numpy(interf_time_np.astype("complex64", copy=False)).to(device)
    stats = benchmark_end_to_end(
        interf_time,
        params=params,
        device=device,
        background_model=background_model,
        peak_model=peak_model,
        background_anchor_model=background_anchor_model,
        peak_anchor_model=peak_anchor_model,
        line_gate_model=line_gate_model,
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
        warmup=args.warmup,
        iters=args.iters,
    )
    payload: dict[str, Any] = {
        "data_root": args.data_root,
        "recorded_names": args.recorded_names,
        "sample_index": args.sample_index,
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
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "stft_params": asdict(params),
        "latency": stats,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
