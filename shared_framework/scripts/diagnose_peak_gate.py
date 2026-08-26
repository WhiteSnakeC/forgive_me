#!/usr/bin/env python3
"""Measure peak-gate localization for peak-gated restoration checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import PeakGatedSpectrogramUNet
from scripts.eval_residual_baseline import load_model
from scripts.train_peak_aware_student import make_peak_mask


def gate_stats_for_batch(gate: torch.Tensor, peak_mask: torch.Tensor) -> dict[str, float]:
    peak = peak_mask.to(gate.dtype)
    nonpeak = 1.0 - peak
    return {
        "gate_peak_sum": float((gate * peak).sum().detach().cpu()),
        "gate_nonpeak_sum": float((gate * nonpeak).sum().detach().cpu()),
        "peak_count": float(peak.sum().detach().cpu()),
        "nonpeak_count": float(nonpeak.sum().detach().cpu()),
        "sample_count": float(gate.shape[0]),
        "bin_count": float(gate.numel()),
    }


def aggregate_gate_stats(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        raise ValueError("gate diagnostic records must not be empty")
    totals = {
        key: sum(record[key] for record in records)
        for key in records[0].keys()
    }
    peak_count = max(totals["peak_count"], 1.0)
    nonpeak_count = max(totals["nonpeak_count"], 1.0)
    bin_count = max(totals["bin_count"], 1.0)
    gate_peak_mean = totals["gate_peak_sum"] / peak_count
    gate_nonpeak_mean = totals["gate_nonpeak_sum"] / nonpeak_count
    return {
        **totals,
        "gate_peak_mean": gate_peak_mean,
        "gate_nonpeak_mean": gate_nonpeak_mean,
        "gate_contrast": gate_peak_mean - gate_nonpeak_mean,
        "gate_ratio": gate_peak_mean / max(gate_nonpeak_mean, 1e-8),
        "peak_fraction": totals["peak_count"] / bin_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--peak-quantile", type=float, default=0.985)
    parser.add_argument("--peak-mask-mode", choices=("pixel", "line", "hybrid"), default="hybrid")
    parser.add_argument("--line-freq-quantile", type=float, default=0.985)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dataset = CachedStftDataset(args.cache)
    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = load_model(Path(args.checkpoint), args.base_channels, device)
    if not isinstance(model, PeakGatedSpectrogramUNet):
        raise TypeError("checkpoint is not a peak-gated model")

    records: list[dict[str, float]] = []
    with torch.no_grad():
        for raw, interf in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            _, aux = model(interf, return_aux=True)
            gate = torch.sigmoid(aux["gate_logits"] / args.gate_temperature)
            peak_mask = make_peak_mask(
                raw,
                peak_quantile=args.peak_quantile,
                peak_mask_mode=args.peak_mask_mode,
                line_freq_quantile=args.line_freq_quantile,
            )
            records.append(gate_stats_for_batch(gate, peak_mask))

    summary: dict[str, Any] = {
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "gate_temperature": args.gate_temperature,
        "peak_quantile": args.peak_quantile,
        "peak_mask_mode": args.peak_mask_mode,
        "line_freq_quantile": args.line_freq_quantile,
        "limit": args.limit,
        "metrics": aggregate_gate_stats(records),
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
