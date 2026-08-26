#!/usr/bin/env python3
"""Benchmark time-series STFT -> one-step restoration -> ISTFT latency."""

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
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_restoration_latency import latency_stats_ms, synchronize
from scripts.eval_residual_baseline import StftParams, load_model, predict
from scripts.mmwaveradar_data import get_file_names, read_numeric_csv, stack_complex_stft


TransformBackend = Literal["scipy-cpu", "torch"]


def load_interf_time_sample(data_root: str | Path, *, recorded_names: bool, sample_index: int) -> np.ndarray:
    """Load one complex interfered time-series sample from the paired CSV quartet."""

    if sample_index < 0:
        raise ValueError("sample_index must be >= 0")
    root = Path(data_root)
    names = get_file_names(recorded_names)
    real = read_numeric_csv(root / names["interf_real"], limit=sample_index + 1)
    imag = read_numeric_csv(root / names["interf_imag"], limit=sample_index + 1)
    if sample_index >= real.shape[0] or sample_index >= imag.shape[0]:
        raise IndexError(f"sample_index {sample_index} out of range for {root}")
    return real[sample_index] + 1j * imag[sample_index]


def input_scale_from_stft(stft_stack: np.ndarray, eps: float = 1e-8) -> float:
    """Use deployable input-only scale; raw target is unavailable at inference."""

    complex_stft = stft_stack[0] + 1j * stft_stack[1]
    return float(max(np.abs(complex_stft).max(), eps))


def tensor_from_interf_time(
    interf_time: np.ndarray,
    params: StftParams,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    stft_stack = stack_complex_stft(interf_time, params)
    scale = input_scale_from_stft(stft_stack)
    normalized = (stft_stack / scale).astype(np.float32, copy=False)
    tensor = torch.from_numpy(normalized).unsqueeze(0).to(device=device, dtype=torch.float32)
    return tensor, scale


def torch_phase_correction(params: StftParams, device: torch.device) -> torch.Tensor:
    """Correct torch.stft phase to match scipy.signal.stft with nperseg < nfft."""

    freqs = torch.fft.fftshift(torch.fft.fftfreq(params.nfft, device=device)) * params.nfft
    offset = (params.nfft - params.nperseg) / 2.0
    phase = torch.exp(1j * 2.0 * torch.pi * freqs * offset / params.nfft)
    return phase[:, None].to(torch.complex64)


def torch_tensor_from_interf_time(
    interf_time: torch.Tensor,
    params: StftParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a normalized model tensor with torch STFT in the SciPy training convention."""

    if not torch.is_complex(interf_time):
        interf_time = interf_time.to(torch.complex64)
    hop_length = params.nperseg - params.noverlap
    window = torch.hann_window(params.nperseg, periodic=True, device=interf_time.device)
    stft = torch.stft(
        interf_time,
        n_fft=params.nfft,
        hop_length=hop_length,
        win_length=params.nperseg,
        window=window,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=params.return_onesided,
        return_complex=True,
    )
    stft = torch.fft.fftshift(stft, dim=0)
    stft = stft / window.sum().to(stft.dtype)
    stft = stft * torch_phase_correction(params, interf_time.device)
    scale = torch.clamp(torch.abs(stft).max(), min=1e-8)
    normalized = stft / scale
    tensor = torch.stack([normalized.real, normalized.imag], dim=0).unsqueeze(0).to(torch.float32)
    return tensor, scale


def istft_from_prediction(prediction: torch.Tensor, scale: float, params: StftParams) -> np.ndarray:
    pred = prediction.detach().cpu().numpy()[0].astype(np.float64, copy=False) * scale
    pred_complex = pred[0] + 1j * pred[1]
    pred_complex = np.fft.ifftshift(pred_complex, axes=0)
    _, pred_time = signal.istft(
        pred_complex,
        fs=params.fs,
        nperseg=params.nperseg,
        noverlap=params.noverlap,
        nfft=params.nfft,
        input_onesided=params.return_onesided,
    )
    return pred_time


def torch_istft_from_prediction(
    prediction: torch.Tensor,
    scale: torch.Tensor,
    params: StftParams,
    *,
    length: int,
) -> torch.Tensor:
    """Invert a prediction tensor from the SciPy training convention with torch ISTFT."""

    pred = prediction[0].to(torch.float32) * scale.to(torch.float32)
    pred_complex = torch.complex(pred[0], pred[1])
    phase = torch_phase_correction(params, pred_complex.device)
    window = torch.hann_window(params.nperseg, periodic=True, device=pred_complex.device)
    torch_stft = pred_complex / phase
    torch_stft = torch_stft * window.sum().to(torch_stft.dtype)
    torch_stft = torch.fft.ifftshift(torch_stft, dim=0)
    return torch.istft(
        torch_stft,
        n_fft=params.nfft,
        hop_length=params.nperseg - params.noverlap,
        win_length=params.nperseg,
        window=window,
        center=True,
        normalized=False,
        onesided=params.return_onesided,
        length=length,
        return_complex=True,
    )


def restore_time_series_once(
    model: torch.nn.Module,
    interf_time: np.ndarray,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
) -> np.ndarray:
    interf_tensor, scale = tensor_from_interf_time(interf_time, params, device)
    with torch.no_grad():
        pred = predict(
            model,
            interf_tensor,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
        synchronize(device)
    return istft_from_prediction(pred, scale, params)


def restore_time_series_once_torch(
    model: torch.nn.Module,
    interf_time: torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
) -> torch.Tensor:
    del device
    interf_tensor, scale = torch_tensor_from_interf_time(interf_time, params)
    with torch.no_grad():
        pred = predict(
            model,
            interf_tensor,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
        synchronize(interf_tensor.device)
    return torch_istft_from_prediction(pred, scale, params, length=int(interf_time.shape[-1]))


def restore_time_series_once_with_timing(
    model: torch.nn.Module,
    interf_time: np.ndarray,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
) -> tuple[np.ndarray, dict[str, float]]:
    start = time.perf_counter()
    interf_tensor, scale = tensor_from_interf_time(interf_time, params, device)
    synchronize(device)
    after_preprocess = time.perf_counter()
    with torch.no_grad():
        pred = predict(
            model,
            interf_tensor,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
        synchronize(device)
    after_model = time.perf_counter()
    pred_time = istft_from_prediction(pred, scale, params)
    after_postprocess = time.perf_counter()
    timings = {
        "preprocess_ms": (after_preprocess - start) * 1000.0,
        "model_ms": (after_model - after_preprocess) * 1000.0,
        "postprocess_ms": (after_postprocess - after_model) * 1000.0,
        "total_ms": (after_postprocess - start) * 1000.0,
    }
    return pred_time, timings


def restore_time_series_once_torch_with_timing(
    model: torch.nn.Module,
    interf_time: torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    start = time.perf_counter()
    interf_tensor, scale = torch_tensor_from_interf_time(interf_time, params)
    synchronize(device)
    after_preprocess = time.perf_counter()
    with torch.no_grad():
        pred = predict(
            model,
            interf_tensor,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
        synchronize(device)
    after_model = time.perf_counter()
    pred_time = torch_istft_from_prediction(pred, scale, params, length=int(interf_time.shape[-1]))
    synchronize(device)
    after_postprocess = time.perf_counter()
    timings = {
        "preprocess_ms": (after_preprocess - start) * 1000.0,
        "model_ms": (after_model - after_preprocess) * 1000.0,
        "postprocess_ms": (after_postprocess - after_model) * 1000.0,
        "total_ms": (after_postprocess - start) * 1000.0,
    }
    return pred_time, timings


def prefixed_stats(prefix: str, values: list[float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in latency_stats_ms(values).items()}


def benchmark_end_to_end(
    model: torch.nn.Module,
    interf_time: np.ndarray | torch.Tensor,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
    warmup: int,
    iters: int,
    transform_backend: TransformBackend = "scipy-cpu",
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
    restore = restore_time_series_once_torch if transform_backend == "torch" else restore_time_series_once
    restore_with_timing = (
        restore_time_series_once_torch_with_timing
        if transform_backend == "torch"
        else restore_time_series_once_with_timing
    )
    for _ in range(warmup):
        restore(
            model,
            interf_time,
            params=params,
            device=device,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
    for _ in range(iters):
        _, step_timings = restore_with_timing(
            model,
            interf_time,
            params=params,
            device=device,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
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
                "preloaded_time_sample_torch_stft_model_istft"
                if transform_backend == "torch"
                else "preloaded_time_sample_cpu_stft_model_istft"
            ),
            "transform_backend": transform_backend,
        }
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--transform-backend", choices=["scipy-cpu", "torch"], default="scipy-cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    params = StftParams()
    model = load_model(Path(args.checkpoint), args.base_channels, device)
    interf_time_np = load_interf_time_sample(
        args.data_root,
        recorded_names=args.recorded_names,
        sample_index=args.sample_index,
    )
    interf_time: np.ndarray | torch.Tensor
    if args.transform_backend == "torch":
        interf_time = torch.from_numpy(interf_time_np.astype(np.complex64, copy=False)).to(device)
    else:
        interf_time = interf_time_np
    stats = benchmark_end_to_end(
        model,
        interf_time,
        params=params,
        device=device,
        gate_threshold=args.gate_threshold,
        gate_temperature=args.gate_temperature,
        warmup=args.warmup,
        iters=args.iters,
        transform_backend=args.transform_backend,
    )
    payload: dict[str, Any] = {
        "data_root": args.data_root,
        "recorded_names": args.recorded_names,
        "sample_index": args.sample_index,
        "checkpoint": args.checkpoint,
        "gate_threshold": args.gate_threshold,
        "gate_temperature": args.gate_temperature,
        "transform_backend": args.transform_backend,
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
