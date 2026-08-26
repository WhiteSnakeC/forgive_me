#!/usr/bin/env python3
"""Evaluate a residual baseline checkpoint with paired restoration metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import (
    PeakGatedSpectrogramUNet,
    ResidualSpectrogramUNet,
    peak_gated_forward_with_gate_control,
)


@dataclass(frozen=True)
class StftParams:
    fs: float = 819.2e6 / 16
    nperseg: int = 256
    noverlap: int = 248
    nfft: int = 512
    return_onesided: bool = False


def stack_to_complex(stft_stack: np.ndarray) -> np.ndarray:
    return stft_stack[0] + 1j * stft_stack[1]


def phase_mae(pred: np.ndarray, raw: np.ndarray) -> float:
    wrapped = np.angle(np.exp(1j * (np.angle(pred) - np.angle(raw))))
    return float(np.mean(np.abs(wrapped)))


def time_domain_nrmse(pred_stft: np.ndarray, raw_stft: np.ndarray, params: StftParams) -> float:
    pred = np.fft.ifftshift(pred_stft, axes=0)
    raw = np.fft.ifftshift(raw_stft, axes=0)
    _, pred_time = signal.istft(
        pred,
        fs=params.fs,
        nperseg=params.nperseg,
        noverlap=params.noverlap,
        nfft=params.nfft,
        input_onesided=params.return_onesided,
    )
    _, raw_time = signal.istft(
        raw,
        fs=params.fs,
        nperseg=params.nperseg,
        noverlap=params.noverlap,
        nfft=params.nfft,
        input_onesided=params.return_onesided,
    )
    length = min(pred_time.shape[-1], raw_time.shape[-1])
    numerator = np.linalg.norm(pred_time[:length] - raw_time[:length])
    denominator = np.linalg.norm(raw_time[:length]) + 1e-8
    return float(numerator / denominator)


def peak_metrics(pred_c: np.ndarray, raw_c: np.ndarray, quantile: float = 0.985) -> dict[str, float]:
    raw_mag = np.abs(raw_c)
    pred_mag = np.abs(pred_c)
    threshold = np.quantile(raw_mag, quantile)
    mask = raw_mag >= threshold
    raw_peak = raw_mag[mask]
    pred_peak = pred_mag[mask]
    return {
        "pred_peak_mag_mae": float(np.mean(np.abs(pred_peak - raw_peak))),
        "pred_peak_mag_ratio": float(np.mean(pred_peak) / (np.mean(raw_peak) + 1e-8)),
        "raw_peak_mag_mean": float(np.mean(raw_peak)),
    }


def line_peak_metrics(pred_c: np.ndarray, raw_c: np.ndarray, freq_quantile: float = 0.985) -> dict[str, float]:
    raw_mag = np.abs(raw_c)
    pred_mag = np.abs(pred_c)
    line_score = raw_mag.mean(axis=1)
    threshold = np.quantile(line_score, freq_quantile)
    line_mask = line_score >= threshold
    raw_line = raw_mag[line_mask, :]
    pred_line = pred_mag[line_mask, :]
    return {
        "pred_line_peak_mag_mae": float(np.mean(np.abs(pred_line - raw_line))),
        "pred_line_peak_mag_ratio": float(np.mean(pred_line) / (np.mean(raw_line) + 1e-8)),
        "raw_line_peak_mag_mean": float(np.mean(raw_line)),
    }


def frequency_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    components: list[np.ndarray] = []
    start: int | None = None
    for index, active in enumerate(mask):
        if active and start is None:
            start = index
        elif not active and start is not None:
            components.append(np.arange(start, index))
            start = None
    if start is not None:
        components.append(np.arange(start, mask.shape[0]))
    return components


def _component_centers(components: list[np.ndarray]) -> list[float]:
    return [float(component.mean()) for component in components if component.size > 0]


def _match_centers(
    raw_centers: list[float],
    pred_centers: list[float],
    radius: float,
) -> tuple[int, float]:
    pairs = sorted(
        (abs(raw - pred), raw_index, pred_index)
        for raw_index, raw in enumerate(raw_centers)
        for pred_index, pred in enumerate(pred_centers)
    )
    used_raw: set[int] = set()
    used_pred: set[int] = set()
    distances: list[float] = []
    for distance, raw_index, pred_index in pairs:
        if distance > radius:
            continue
        if raw_index in used_raw or pred_index in used_pred:
            continue
        used_raw.add(raw_index)
        used_pred.add(pred_index)
        distances.append(float(distance))
    if not distances:
        return 0, float("nan")
    return len(distances), float(np.mean(distances))


def line_target_metrics(
    pred_c: np.ndarray,
    raw_c: np.ndarray,
    *,
    freq_quantile: float = 0.985,
    match_radius: float = 2.0,
    continuity_threshold_ratio: float = 0.5,
) -> dict[str, float]:
    raw_mag = np.abs(raw_c)
    pred_mag = np.abs(pred_c)
    raw_line_score = raw_mag.mean(axis=1)
    pred_line_score = pred_mag.mean(axis=1)
    threshold = float(np.quantile(raw_line_score, freq_quantile))
    raw_mask = raw_line_score >= threshold
    pred_mask = pred_line_score >= threshold

    raw_components = frequency_components(raw_mask)
    pred_components = frequency_components(pred_mask)
    raw_count = len(raw_components)
    pred_count = len(pred_components)
    match_count, center_mae = _match_centers(
        _component_centers(raw_components),
        _component_centers(pred_components),
        radius=match_radius,
    )
    if np.isnan(center_mae):
        center_mae = float(raw_mag.shape[0] if raw_count or pred_count else 0.0)

    true_positive_bins = float(np.logical_and(raw_mask, pred_mask).sum())
    pred_bins = float(pred_mask.sum())
    raw_bins = float(raw_mask.sum())
    precision = true_positive_bins / pred_bins if pred_bins else 0.0
    recall = true_positive_bins / raw_bins if raw_bins else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    continuity_scores: list[float] = []
    for component in raw_components:
        if component.size == 0:
            continue
        component_raw = raw_mag[component, :]
        component_pred = pred_mag[component, :]
        component_threshold = float(component_raw.mean()) * continuity_threshold_ratio
        active = component_pred.max(axis=0) >= component_threshold
        continuity_scores.append(float(active.mean()))

    return {
        "raw_line_target_count": float(raw_count),
        "pred_line_target_count": float(pred_count),
        "pred_line_target_count_abs_error": float(abs(pred_count - raw_count)),
        "pred_line_target_match_count": float(match_count),
        "pred_line_target_recall": float(match_count / raw_count) if raw_count else 0.0,
        "pred_line_target_precision": float(match_count / pred_count) if pred_count else 0.0,
        "pred_line_target_center_mae_bins": center_mae,
        "pred_line_target_bin_precision": float(precision),
        "pred_line_target_bin_recall": float(recall),
        "pred_line_target_bin_f1": float(f1),
        "pred_line_target_continuity": float(np.mean(continuity_scores)) if continuity_scores else 0.0,
    }


def complex_metrics(pred: np.ndarray, raw: np.ndarray, interf: np.ndarray, params: StftParams) -> dict[str, float]:
    pred_c = stack_to_complex(pred)
    raw_c = stack_to_complex(raw)
    interf_c = stack_to_complex(interf)
    metrics = {
        "pred_complex_mse": float(np.mean(np.abs(pred_c - raw_c) ** 2)),
        "input_complex_mse": float(np.mean(np.abs(interf_c - raw_c) ** 2)),
        "pred_complex_mae": float(np.mean(np.abs(pred_c - raw_c))),
        "input_complex_mae": float(np.mean(np.abs(interf_c - raw_c))),
        "pred_mag_mse": float(np.mean((np.abs(pred_c) - np.abs(raw_c)) ** 2)),
        "input_mag_mse": float(np.mean((np.abs(interf_c) - np.abs(raw_c)) ** 2)),
        "pred_mag_mae": float(np.mean(np.abs(np.abs(pred_c) - np.abs(raw_c)))),
        "input_mag_mae": float(np.mean(np.abs(np.abs(interf_c) - np.abs(raw_c)))),
        "pred_phase_mae": phase_mae(pred_c, raw_c),
        "input_phase_mae": phase_mae(interf_c, raw_c),
        "pred_time_nrmse": time_domain_nrmse(pred_c, raw_c, params),
        "input_time_nrmse": time_domain_nrmse(interf_c, raw_c, params),
    }
    metrics.update(peak_metrics(pred_c, raw_c))
    metrics.update(line_peak_metrics(pred_c, raw_c))
    metrics.update(line_target_metrics(pred_c, raw_c))
    return metrics


def save_visualization(
    path: Path,
    *,
    interf: np.ndarray,
    pred: np.ndarray,
    raw: np.ndarray,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    interf_mag = np.abs(stack_to_complex(interf))
    pred_mag = np.abs(stack_to_complex(pred))
    raw_mag = np.abs(stack_to_complex(raw))
    error_mag = np.abs(stack_to_complex(pred - raw))
    images = [
        ("interf |STFT|", interf_mag),
        ("pred |STFT|", pred_mag),
        ("raw |STFT|", raw_mag),
        ("error |pred-raw|", error_mag),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for axis, (name, image) in zip(axes, images):
        im = axis.imshow(np.log1p(image), aspect="auto", origin="lower", cmap="magma")
        axis.set_title(name)
        axis.set_xlabel("time frame")
        axis.set_ylabel("frequency bin")
        fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-first", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    return parser.parse_args()


def load_model(checkpoint_path: Path, base_channels: int | None, device: torch.device) -> ResidualSpectrogramUNet:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    channels = base_channels or int(checkpoint_args.get("base_channels", 32))
    model_type = checkpoint_args.get("model_type", "residual")
    if model_type == "peak-gated":
        model = PeakGatedSpectrogramUNet(base_channels=channels).to(device)
    else:
        model = ResidualSpectrogramUNet(base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def predict(
    model: torch.nn.Module,
    interf: torch.Tensor,
    gate_threshold: float | None = None,
    gate_temperature: float = 1.0,
) -> torch.Tensor:
    if isinstance(model, PeakGatedSpectrogramUNet) and (
        gate_threshold is not None or gate_temperature != 1.0
    ):
        _, aux = model(interf, return_aux=True)
        return peak_gated_forward_with_gate_control(
            interf,
            aux["background_residual"],
            aux["peak_residual"],
            aux["gate_logits"],
            gate_threshold=gate_threshold,
            gate_temperature=gate_temperature,
        )
    output = model(interf)
    if isinstance(output, tuple):
        return output[0]
    return output


def aggregate(metrics: list[dict[str, float]]) -> dict[str, float]:
    keys = metrics[0].keys()
    return {key: float(np.mean([item[key] for item in metrics])) for key in keys}


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    params = StftParams()
    dataset = CachedStftDataset(args.cache, return_scale=True)
    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = load_model(Path(args.checkpoint), args.base_channels, device)

    all_metrics: list[dict[str, float]] = []
    sample_index = 0
    with torch.no_grad(), (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            pred = predict(
                model,
                interf,
                gate_threshold=args.gate_threshold,
                gate_temperature=args.gate_temperature,
            )
            for batch_index in range(raw.shape[0]):
                scalar = float(scale[batch_index])
                raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                metrics = complex_metrics(pred_np, raw_np, interf_np, params)
                metrics["sample_index"] = float(sample_index)
                all_metrics.append(metrics)
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                if sample_index < args.save_first:
                    save_visualization(
                        out_dir / "figures" / f"sample_{sample_index:04d}.png",
                        interf=interf_np,
                        pred=pred_np,
                        raw=raw_np,
                        title=f"sample {sample_index}",
                    )
                sample_index += 1

    summary: dict[str, Any] = {
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "gate_threshold": args.gate_threshold,
        "gate_temperature": args.gate_temperature,
        "count": len(all_metrics),
        "stft_params": asdict(params),
        "metrics": aggregate(all_metrics),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
