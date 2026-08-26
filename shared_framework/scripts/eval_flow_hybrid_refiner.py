#!/usr/bin/env python3
"""Evaluate a Flow hybrid refiner checkpoint with paired restoration metrics."""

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
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization
from scripts.train_flow_hybrid_refiner import batch_istft_from_stft_stack, build_refiner_model, make_refiner_input
from scripts.train_flow_hybrid_student import build_teacher


def parse_index_list(value: str | None) -> list[int] | None:
    if value is None:
        return None
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.exists() else value
    values = [item.strip() for item in text.replace("\n", ",").split(",") if item.strip()]
    return [int(item) for item in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-indices", default=None)
    parser.add_argument("--save-first", type=int, default=16)
    return parser.parse_args()


def nrmse_and_sinr_per_sample(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    error = torch.linalg.vector_norm(pred - target, dim=1)
    denom = torch.linalg.vector_norm(target, dim=1).clamp_min(eps)
    nrmse = error / denom
    sinr = -20.0 * torch.log10(nrmse.clamp_min(eps))
    return nrmse, sinr


def time_range_metrics_per_sample(
    pred: torch.Tensor,
    raw: torch.Tensor,
    scale: torch.Tensor,
    params: StftParams,
) -> dict[str, torch.Tensor]:
    pred_time = batch_istft_from_stft_stack(pred, scale, params)
    raw_time = batch_istft_from_stft_stack(raw, scale, params)
    time_nrmse, time_sinr = nrmse_and_sinr_per_sample(pred_time, raw_time)
    pred_range = torch.abs(torch.fft.fftshift(torch.fft.fft(pred_time, dim=1) / pred_time.shape[1], dim=1))
    raw_range = torch.abs(torch.fft.fftshift(torch.fft.fft(raw_time, dim=1) / raw_time.shape[1], dim=1))
    half = pred_range.shape[1] // 2
    range_nrmse, range_sinr = nrmse_and_sinr_per_sample(pred_range[:, half:], raw_range[:, half:])
    return {
        "time_domain_nrmse": time_nrmse.detach().cpu(),
        "time_domain_sinr_db": time_sinr.detach().cpu(),
        "range_abs_nrmse": range_nrmse.detach().cpu(),
        "range_abs_sinr_db": range_sinr.detach().cpu(),
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    params = StftParams()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    if checkpoint_args.get("model_type") != "flow-hybrid-refiner":
        raise ValueError(f"{args.checkpoint} is not a flow-hybrid-refiner checkpoint")
    refiner = build_refiner_model(int(checkpoint_args.get("base_channels", 16))).to(device)
    refiner.load_state_dict(checkpoint["model"])
    refiner.eval()
    teacher_args = argparse.Namespace(**checkpoint_args)
    teacher = build_teacher(teacher_args, device)

    dataset = CachedStftDataset(args.cache, return_scale=True)
    sample_indices = parse_index_list(args.sample_indices)
    if sample_indices is not None:
        dataset = Subset(dataset, sample_indices)
    elif args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_metrics: list[dict[str, float]] = []
    teacher_metrics: list[dict[str, float]] = []
    display_indices = sample_indices
    with torch.no_grad(), (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for local_index, (raw, interf, scale) in enumerate(loader):
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            teacher_pred, _, _, gate = teacher.predict_components(interf)
            raw_pred = refiner(make_refiner_input(teacher_pred, interf))
            refine_region = checkpoint_args.get("refine_region", "all")
            if refine_region == "outside-line":
                threshold = float(checkpoint_args.get("refine_gate_threshold", 0.3))
                line_mask = (gate[:, :1] >= threshold).to(raw_pred.dtype).expand_as(raw_pred)
                pred = teacher_pred + (raw_pred - teacher_pred) * (1.0 - line_mask)
            elif refine_region == "all":
                pred = raw_pred
            else:
                raise ValueError(f"unknown refine region: {refine_region}")
            batch_extra = time_range_metrics_per_sample(pred, raw, scale.to(device).float(), params)
            batch_teacher_extra = time_range_metrics_per_sample(teacher_pred, raw, scale.to(device).float(), params)
            for batch_index in range(raw.shape[0]):
                scalar = float(scale[batch_index])
                source_index = (
                    int(display_indices[local_index * args.batch_size + batch_index])
                    if display_indices is not None
                    else local_index * args.batch_size + batch_index
                )
                raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                teacher_np = teacher_pred[batch_index].detach().cpu().numpy() * scalar
                pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                item_metrics = complex_metrics(pred_np, raw_np, interf_np, params)
                item_teacher = complex_metrics(teacher_np, raw_np, interf_np, params)
                for key, values in batch_extra.items():
                    item_metrics[key] = float(values[batch_index])
                for key, values in batch_teacher_extra.items():
                    item_teacher[key] = float(values[batch_index])
                item_metrics["sample_index"] = float(source_index)
                all_metrics.append(item_metrics)
                teacher_metrics.append(item_teacher)
                handle.write(json.dumps(item_metrics, ensure_ascii=False) + "\n")
                if len(all_metrics) <= args.save_first:
                    save_visualization(
                        out_dir / "figures" / f"sample_{source_index:04d}.png",
                        interf=interf_np,
                        pred=pred_np,
                        raw=raw_np,
                        title=f"flow hybrid refiner sample {source_index}",
                    )
                    save_visualization(
                        out_dir / "teacher_figures" / f"sample_{source_index:04d}.png",
                        interf=interf_np,
                        pred=teacher_np,
                        raw=raw_np,
                        title=f"flow hybrid teacher sample {source_index}",
                    )

    summary: dict[str, Any] = {
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "count": len(all_metrics),
        "sample_indices": sample_indices,
        "stft_params": asdict(params),
        "metrics": aggregate(all_metrics),
        "teacher_metrics": aggregate(teacher_metrics),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
