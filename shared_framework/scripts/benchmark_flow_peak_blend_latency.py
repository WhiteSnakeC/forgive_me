#!/usr/bin/env python3
"""Benchmark latency for the two-Flow peak/background blend."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_end_to_end_restoration_latency import (
    input_scale_from_stft,
    istft_from_prediction,
    load_interf_time_sample,
    prefixed_stats,
    tensor_from_interf_time,
    torch_istft_from_prediction,
    torch_tensor_from_interf_time,
)
from scripts.benchmark_restoration_latency import (
    benchmark_predictor,
    first_interf_batch,
    latency_stats_ms,
    synchronize,
)
from scripts.eval_flow_peak_blend import (
    blend_predictions,
    load_flow_model,
    make_peak_gate,
    select_gate_source,
)
from scripts.eval_residual_baseline import StftParams
from scripts.mmwaveradar_data import stack_complex_stft
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


TransformBackend = Literal["scipy-cpu", "torch"]


class FlowPeakBlendPredictor(torch.nn.Module):
    def __init__(
        self,
        *,
        background_model: torch.nn.Module,
        background_anchor_model: torch.nn.Module | None,
        peak_model: torch.nn.Module,
        peak_anchor_model: torch.nn.Module | None,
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
    ) -> None:
        super().__init__()
        self.background_model = background_model
        self.background_anchor_model = background_anchor_model
        self.peak_model = peak_model
        self.peak_anchor_model = peak_anchor_model
        self.background_nfe = background_nfe
        self.peak_nfe = peak_nfe
        self.gate_mode = gate_mode
        self.gate_source = gate_source
        self.freq_quantile = freq_quantile
        self.outer_freq_quantile = outer_freq_quantile
        self.pixel_quantile = pixel_quantile
        self.freq_radius = freq_radius
        self.blend_alpha = blend_alpha
        self.outer_blend_alpha = outer_blend_alpha

    def forward(self, interf: torch.Tensor) -> torch.Tensor:
        background_anchor = make_anchor(self.background_anchor_model, interf)
        peak_anchor = make_anchor(self.peak_anchor_model, interf)
        background = flow_sample(self.background_model, background_anchor, self.background_nfe)
        peak = flow_sample(self.peak_model, peak_anchor, self.peak_nfe)
        source = select_gate_source(self.gate_source, interf, background, peak)
        gate = make_peak_gate(
            source,
            mode=self.gate_mode,
            freq_quantile=self.freq_quantile,
            outer_freq_quantile=self.outer_freq_quantile,
            pixel_quantile=self.pixel_quantile,
            freq_radius=self.freq_radius,
            outer_alpha_ratio=self.outer_blend_alpha / self.blend_alpha,
        )
        return blend_predictions(background, peak, gate, self.blend_alpha)


def build_predictor(args: argparse.Namespace, device: torch.device) -> FlowPeakBlendPredictor:
    return FlowPeakBlendPredictor(
        background_model=load_flow_model(Path(args.background_checkpoint), device),
        background_anchor_model=load_anchor_model(args.background_anchor_checkpoint, None, device),
        peak_model=load_flow_model(Path(args.peak_checkpoint), device),
        peak_anchor_model=load_anchor_model(args.peak_anchor_checkpoint, None, device),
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
    ).eval()


def restore_flow_once(
    predictor: torch.nn.Module,
    interf_time: np.ndarray,
    *,
    params: StftParams,
    device: torch.device,
) -> np.ndarray:
    interf_tensor, scale = tensor_from_interf_time(interf_time, params, device)
    with torch.no_grad():
        pred = predictor(interf_tensor)
        synchronize(device)
    return istft_from_prediction(pred, scale, params)


def restore_flow_once_torch(
    predictor: torch.nn.Module,
    interf_time: torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
) -> torch.Tensor:
    del device
    interf_tensor, scale = torch_tensor_from_interf_time(interf_time, params)
    with torch.no_grad():
        pred = predictor(interf_tensor)
        synchronize(interf_tensor.device)
    return torch_istft_from_prediction(pred, scale, params, length=int(interf_time.shape[-1]))


def restore_flow_once_with_timing(
    predictor: torch.nn.Module,
    interf_time: np.ndarray,
    *,
    params: StftParams,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    start = time.perf_counter()
    interf_tensor, scale = tensor_from_interf_time(interf_time, params, device)
    synchronize(device)
    after_preprocess = time.perf_counter()
    with torch.no_grad():
        pred = predictor(interf_tensor)
        synchronize(device)
    after_model = time.perf_counter()
    pred_time = istft_from_prediction(pred, scale, params)
    after_postprocess = time.perf_counter()
    return pred_time, {
        "preprocess_ms": (after_preprocess - start) * 1000.0,
        "model_ms": (after_model - after_preprocess) * 1000.0,
        "postprocess_ms": (after_postprocess - after_model) * 1000.0,
        "total_ms": (after_postprocess - start) * 1000.0,
    }


def restore_flow_once_torch_with_timing(
    predictor: torch.nn.Module,
    interf_time: torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    start = time.perf_counter()
    interf_tensor, scale = torch_tensor_from_interf_time(interf_time, params)
    synchronize(device)
    after_preprocess = time.perf_counter()
    with torch.no_grad():
        pred = predictor(interf_tensor)
        synchronize(device)
    after_model = time.perf_counter()
    pred_time = torch_istft_from_prediction(pred, scale, params, length=int(interf_time.shape[-1]))
    synchronize(device)
    after_postprocess = time.perf_counter()
    return pred_time, {
        "preprocess_ms": (after_preprocess - start) * 1000.0,
        "model_ms": (after_model - after_preprocess) * 1000.0,
        "postprocess_ms": (after_postprocess - after_model) * 1000.0,
        "total_ms": (after_postprocess - start) * 1000.0,
    }


def benchmark_end_to_end_flow(
    predictor: torch.nn.Module,
    interf_time: np.ndarray | torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
    warmup: int,
    iters: int,
    transform_backend: TransformBackend,
) -> dict[str, float | int | str]:
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if iters <= 0:
        raise ValueError("iters must be > 0")
    timings: dict[str, list[float]] = {
        "total": [],
        "preprocess": [],
        "model": [],
        "postprocess": [],
    }
    restore = restore_flow_once_torch if transform_backend == "torch" else restore_flow_once
    restore_with_timing = (
        restore_flow_once_torch_with_timing
        if transform_backend == "torch"
        else restore_flow_once_with_timing
    )
    for _ in range(warmup):
        restore(predictor, interf_time, params=params, device=device)
    for _ in range(iters):
        _, step_timings = restore_with_timing(predictor, interf_time, params=params, device=device)
        timings["total"].append(step_timings["total_ms"])
        timings["preprocess"].append(step_timings["preprocess_ms"])
        timings["model"].append(step_timings["model_ms"])
        timings["postprocess"].append(step_timings["postprocess_ms"])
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
            "scope": (
                "flow_peak_blend_preloaded_time_sample_torch_stft_model_istft"
                if transform_backend == "torch"
                else "flow_peak_blend_preloaded_time_sample_cpu_stft_model_istft"
            ),
            "transform_backend": transform_backend,
        }
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-scope", choices=("model", "end-to-end"), default="model")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--background-nfe", type=int, default=4)
    parser.add_argument("--peak-nfe", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gate-mode", choices=("line", "pixel", "hybrid", "banded-line"), default="banded-line")
    parser.add_argument(
        "--gate-source",
        choices=("interf", "background", "peak", "difference"),
        default="difference",
    )
    parser.add_argument("--freq-quantile", type=float, default=0.985)
    parser.add_argument("--outer-freq-quantile", type=float, default=0.980)
    parser.add_argument("--pixel-quantile", type=float, default=0.995)
    parser.add_argument("--freq-radius", type=int, default=0)
    parser.add_argument("--blend-alpha", type=float, default=1.25)
    parser.add_argument("--outer-blend-alpha", type=float, default=1.2)
    parser.add_argument("--transform-backend", choices=["scipy-cpu", "torch"], default="torch")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.benchmark_scope == "model" and args.cache is None:
        raise SystemExit("--cache is required for --benchmark-scope model")
    if args.benchmark_scope == "end-to-end" and args.data_root is None:
        raise SystemExit("--data-root is required for --benchmark-scope end-to-end")

    device = torch.device(args.device)
    params = StftParams()
    predictor = build_predictor(args, device)

    if args.benchmark_scope == "model":
        sample = first_interf_batch(args.cache, args.batch_size, args.num_workers, device)
        stats = benchmark_predictor(
            predictor,
            sample,
            device=device,
            warmup=args.warmup,
            iters=args.iters,
        )
        input_scale = None
    else:
        interf_time_np = load_interf_time_sample(
            args.data_root,
            recorded_names=args.recorded_names,
            sample_index=args.sample_index,
        )
        if args.transform_backend == "torch":
            interf_time: np.ndarray | torch.Tensor = torch.from_numpy(
                interf_time_np.astype(np.complex64, copy=False)
            ).to(device)
        else:
            interf_time = interf_time_np
        stats = benchmark_end_to_end_flow(
            predictor,
            interf_time,
            params=params,
            device=device,
            warmup=args.warmup,
            iters=args.iters,
            transform_backend=args.transform_backend,
        )
        input_scale = input_scale_from_stft(stack_complex_stft(interf_time_np, params))

    payload: dict[str, Any] = {
        "benchmark_scope": args.benchmark_scope,
        "cache": args.cache,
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
        "transform_backend": args.transform_backend,
        "input_scale": input_scale,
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
