#!/usr/bin/env python3
"""Evaluate a conditional Rectified Flow teacher with paired metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import (
    ConditionalVelocityUNet,
    conditional_velocity_has_line_aux_state,
    conditional_velocity_positive_channels_from_state_dict,
)
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor, make_positive_line_condition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--anchor-checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nfe", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-first", type=int, default=16)
    parser.add_argument("--positive-condition-source", choices=("none", "raw", "self-aux"), default="none")
    parser.add_argument("--positive-condition-freq-quantile", type=float, default=0.985)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--self-positive-topk", type=int, default=0)
    return parser.parse_args()


def load_flow_model(path: Path, device: torch.device) -> ConditionalVelocityUNet:
    checkpoint = torch.load(path, map_location=device)
    channels = int(checkpoint.get("args", {}).get("base_channels", 32))
    positive_channels = conditional_velocity_positive_channels_from_state_dict(checkpoint["model"])
    line_aux = conditional_velocity_has_line_aux_state(checkpoint["model"])
    model = ConditionalVelocityUNet(
        base_channels=channels,
        positive_condition_channels=positive_channels,
        line_aux=line_aux,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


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
    model = load_flow_model(Path(args.checkpoint), device)
    anchor_model = load_anchor_model(args.anchor_checkpoint, None, device)

    all_metrics: list[dict[str, float]] = []
    sample_index = 0
    with torch.no_grad(), (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            anchor = make_anchor(anchor_model, interf)
            positive_condition = None
            if model.positive_condition_channels > 0 and args.positive_condition_source == "raw":
                positive_condition = make_positive_line_condition(
                    raw,
                    freq_quantile=args.positive_condition_freq_quantile,
                )
            pred = flow_sample(
                model,
                anchor,
                args.nfe,
                positive_condition=positive_condition,
                cfg_scale=args.cfg_scale,
                self_positive_condition=args.positive_condition_source == "self-aux",
                self_positive_topk=args.self_positive_topk,
            )
            for batch_index in range(raw.shape[0]):
                scalar = float(scale[batch_index])
                raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                anchor_np = anchor[batch_index].detach().cpu().numpy() * scalar
                pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                metrics = complex_metrics(pred_np, raw_np, interf_np, params)
                anchor_metrics = complex_metrics(anchor_np, raw_np, interf_np, params)
                metrics["anchor_complex_mse"] = anchor_metrics["pred_complex_mse"]
                metrics["anchor_mag_mse"] = anchor_metrics["pred_mag_mse"]
                metrics["anchor_phase_mae"] = anchor_metrics["pred_phase_mae"]
                metrics["anchor_time_nrmse"] = anchor_metrics["pred_time_nrmse"]
                metrics["sample_index"] = float(sample_index)
                all_metrics.append(metrics)
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                if sample_index < args.save_first:
                    save_visualization(
                        out_dir / "figures" / f"sample_{sample_index:04d}.png",
                        interf=interf_np,
                        pred=pred_np,
                        raw=raw_np,
                        title=f"flow teacher sample {sample_index}, nfe={args.nfe}",
                    )
                sample_index += 1

    summary: dict[str, Any] = {
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "anchor_checkpoint": args.anchor_checkpoint,
        "nfe": args.nfe,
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
