#!/usr/bin/env python3
"""Evaluate a task-specific peak-gated ensemble for mmWave STFT restoration."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import ResidualSpectrogramUNet
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--freq-quantile", type=float, default=0.985)
    parser.add_argument("--freq-radius", type=int, default=1)
    parser.add_argument("--save-first", type=int, default=16)
    return parser.parse_args()


def load_residual_model(path: Path, device: torch.device) -> ResidualSpectrogramUNet:
    checkpoint = torch.load(path, map_location=device)
    channels = int(checkpoint.get("args", {}).get("base_channels", 32))
    model = ResidualSpectrogramUNet(base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def persistent_line_gate(interf: torch.Tensor, quantile: float, radius: int) -> torch.Tensor:
    mag = torch.sqrt(interf[:, 0].square() + interf[:, 1].square() + 1e-8)
    freq_score = mag.median(dim=-1).values
    threshold = torch.quantile(freq_score, quantile, dim=1)
    gate_freq = freq_score >= threshold[:, None]
    if radius > 0:
        expanded = gate_freq.clone()
        for offset in range(1, radius + 1):
            expanded[:, offset:] |= gate_freq[:, :-offset]
            expanded[:, :-offset] |= gate_freq[:, offset:]
        gate_freq = expanded
    gate = gate_freq[:, None, :, None].to(interf.dtype)
    return gate.expand(-1, 2, -1, interf.shape[-1])


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    params = StftParams()
    dataset = CachedStftDataset(args.cache, return_scale=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    background_model = load_residual_model(Path(args.background_checkpoint), device)
    peak_model = load_residual_model(Path(args.peak_checkpoint), device)

    all_metrics: list[dict[str, float]] = []
    sample_index = 0
    with torch.no_grad(), (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            background = background_model(interf)
            peak = peak_model(interf)
            gate = persistent_line_gate(interf, args.freq_quantile, args.freq_radius)
            pred = background * (1.0 - gate) + peak * gate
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
                        title=f"peak-gated ensemble sample {sample_index}",
                    )
                sample_index += 1

    summary: dict[str, Any] = {
        "cache": args.cache,
        "background_checkpoint": args.background_checkpoint,
        "peak_checkpoint": args.peak_checkpoint,
        "count": len(all_metrics),
        "freq_quantile": args.freq_quantile,
        "freq_radius": args.freq_radius,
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
