#!/usr/bin/env python3
"""Run the realtime GPU restoration pipeline on recorded time-series samples."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_end_to_end_restoration_latency import (
    torch_istft_from_prediction,
    torch_tensor_from_interf_time,
)
from scripts.eval_residual_baseline import (
    StftParams,
    aggregate,
    complex_metrics,
    load_model,
    predict,
    save_visualization,
)
from scripts.mmwaveradar_data import get_file_names, read_numeric_csv, stack_complex_stft


def parse_sample_indices(value: str) -> list[int]:
    indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not indices:
        raise ValueError("sample index list must not be empty")
    if any(index < 0 for index in indices):
        raise ValueError("sample indices must be >= 0")
    return indices


def load_time_arrays(
    root: str | Path,
    *,
    recorded_names: bool,
    max_index: int,
) -> dict[str, np.ndarray]:
    names = get_file_names(recorded_names)
    root = Path(root)
    arrays = {
        key: read_numeric_csv(root / filename, limit=max_index + 1)
        for key, filename in names.items()
    }
    for key, array in arrays.items():
        if max_index >= array.shape[0]:
            raise IndexError(f"max sample index {max_index} out of range for {key}: {array.shape[0]}")
    return arrays


def complex_sample(arrays: dict[str, np.ndarray], prefix: str, sample_index: int) -> np.ndarray:
    if prefix == "interf":
        real_key, imag_key = "interf_real", "interf_imag"
    elif prefix == "raw":
        real_key, imag_key = "raw_real", "raw_imag"
    else:
        raise ValueError(f"unsupported prefix: {prefix}")
    return arrays[real_key][sample_index] + 1j * arrays[imag_key][sample_index]


def direct_time_metrics(pred_time: np.ndarray, raw_time: np.ndarray, interf_time: np.ndarray) -> dict[str, float]:
    length = min(pred_time.shape[-1], raw_time.shape[-1], interf_time.shape[-1])
    pred = pred_time[:length]
    raw = raw_time[:length]
    interf = interf_time[:length]
    denominator = np.linalg.norm(raw) + 1e-8
    return {
        "direct_pred_time_nrmse": float(np.linalg.norm(pred - raw) / denominator),
        "direct_input_time_nrmse": float(np.linalg.norm(interf - raw) / denominator),
        "direct_pred_time_mae": float(np.mean(np.abs(pred - raw))),
        "direct_input_time_mae": float(np.mean(np.abs(interf - raw))),
    }


def restore_sample(
    model: torch.nn.Module,
    interf_time: np.ndarray,
    *,
    params: StftParams,
    device: torch.device,
    gate_threshold: float | None,
    gate_temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    interf_tensor = torch.from_numpy(interf_time.astype(np.complex64, copy=False)).to(device)
    model_input, scale = torch_tensor_from_interf_time(interf_tensor, params)
    with torch.no_grad():
        pred = predict(
            model,
            model_input,
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
    restored_time = torch_istft_from_prediction(pred, scale, params, length=interf_time.shape[-1])
    pred_stft = pred.detach().cpu().numpy()[0].astype(np.float64, copy=False) * float(scale.detach().cpu())
    return pred_stft, restored_time.detach().cpu().numpy()


def save_time_plot(
    path: Path,
    *,
    interf_time: np.ndarray,
    restored_time: np.ndarray,
    raw_time: np.ndarray,
    title: str,
    max_points: int = 256,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = min(max_points, interf_time.shape[-1], restored_time.shape[-1], raw_time.shape[-1])
    x_axis = np.arange(count)
    series = [
        ("real", interf_time.real[:count], restored_time.real[:count], raw_time.real[:count]),
        ("imag", interf_time.imag[:count], restored_time.imag[:count], raw_time.imag[:count]),
        ("magnitude", np.abs(interf_time[:count]), np.abs(restored_time[:count]), np.abs(raw_time[:count])),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    for axis, (name, interf, restored, raw) in zip(axes, series):
        axis.plot(x_axis, interf, label="interf", linewidth=1.0, alpha=0.75)
        axis.plot(x_axis, restored, label="restored", linewidth=1.0, alpha=0.9)
        axis.plot(x_axis, raw, label="raw", linewidth=1.0, alpha=0.75)
        axis.set_title(name)
        axis.set_xlabel("time index")
        axis.grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--recorded-names", action="store_true")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample-indices", default="0,100,331,603")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--time-plot-points", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    samples_dir = out_dir / "samples"
    figures_dir = out_dir / "figures"
    samples_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    params = StftParams()
    device = torch.device(args.device)
    model = load_model(Path(args.checkpoint), args.base_channels, device)
    sample_indices = parse_sample_indices(args.sample_indices)
    arrays = load_time_arrays(
        args.data_root,
        recorded_names=args.recorded_names,
        max_index=max(sample_indices),
    )

    all_metrics: list[dict[str, float]] = []
    sample_records: list[dict[str, Any]] = []
    with (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for sample_index in sample_indices:
            interf_time = complex_sample(arrays, "interf", sample_index)
            raw_time = complex_sample(arrays, "raw", sample_index)
            pred_stft, restored_time = restore_sample(
                model,
                interf_time,
                params=params,
                device=device,
                gate_threshold=args.gate_threshold,
                gate_temperature=args.gate_temperature,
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
                title=f"sample {sample_index} STFT restoration",
            )
            save_time_plot(
                time_figure,
                interf_time=interf_time,
                restored_time=restored_time,
                raw_time=raw_time,
                title=f"sample {sample_index} time restoration",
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
        "checkpoint": args.checkpoint,
        "gate_threshold": args.gate_threshold,
        "gate_temperature": args.gate_temperature,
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
