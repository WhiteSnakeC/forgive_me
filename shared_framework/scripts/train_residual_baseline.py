#!/usr/bin/env python3
"""Train the shape-native direct residual baseline on cached STFT tensors."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import (
    LossWeights,
    PeakGatedSpectrogramUNet,
    ResidualSpectrogramUNet,
    peak_gated_restoration_loss,
    restoration_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--model-type", choices=("residual", "peak-gated"), default="residual")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=50)
    parser.add_argument("--loss-raw-focus", type=float, default=4.0)
    parser.add_argument("--loss-residual-focus", type=float, default=1.5)
    parser.add_argument("--loss-interference-suppression", type=float, default=0.2)
    parser.add_argument("--loss-peak-focus", type=float, default=0.0)
    parser.add_argument("--loss-peak-quantile", type=float, default=0.985)
    parser.add_argument("--loss-peak-mag-l1", type=float, default=0.0)
    return parser.parse_args()


def predict(model: torch.nn.Module, interf: torch.Tensor) -> torch.Tensor:
    output = model(interf)
    if isinstance(output, tuple):
        return output[0]
    return output


def build_model(model_type: str, base_channels: int) -> torch.nn.Module:
    if model_type == "residual":
        return ResidualSpectrogramUNet(base_channels=base_channels)
    if model_type == "peak-gated":
        return PeakGatedSpectrogramUNet(base_channels=base_channels)
    raise ValueError(f"unknown model type: {model_type}")


def maybe_subset(dataset: CachedStftDataset, limit: int | None):
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, range(limit))


def aggregate(metrics: Iterable[dict[str, float]]) -> dict[str, float]:
    values = list(metrics)
    if not values:
        return {}
    keys = values[0].keys()
    return {key: sum(item[key] for item in values) / len(values) for key in keys}


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_weights: LossWeights,
) -> dict[str, float]:
    model.eval()
    all_metrics = []
    with torch.no_grad():
        for raw, interf in loader:
            raw = raw.to(device, non_blocking=True).float()
            interf = interf.to(device, non_blocking=True).float()
            pred = predict(model, interf)
            _, metrics = restoration_loss(pred, raw, interf, loss_weights)
            all_metrics.append(metrics)
    return aggregate(all_metrics)


def measure_latency(
    model: torch.nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    model.eval()
    sample = sample[:1].to(device).float()
    with torch.no_grad():
        for _ in range(warmup):
            _ = predict(model, sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(iters):
            start = time.perf_counter()
            _ = predict(model, sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    timings_t = torch.tensor(timings)
    return {
        "latency_ms_mean": float(timings_t.mean()),
        "latency_ms_p50": float(timings_t.quantile(0.50)),
        "latency_ms_p95": float(timings_t.quantile(0.95)),
    }


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_dataset = maybe_subset(CachedStftDataset(args.train_cache), args.max_train_samples)
    eval_dataset = maybe_subset(CachedStftDataset(args.eval_cache), args.max_eval_samples)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model_type, args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_weights = LossWeights(
        raw_focus=args.loss_raw_focus,
        residual_focus=args.loss_residual_focus,
        interference_suppression=args.loss_interference_suppression,
        peak_focus=args.loss_peak_focus,
        peak_quantile=args.loss_peak_quantile,
        peak_mag_l1=args.loss_peak_mag_l1,
    )
    best_eval_mse = float("inf")
    metrics_path = work_dir / "metrics.jsonl"

    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_metrics = []
            for step, (raw, interf) in enumerate(train_loader, start=1):
                raw = raw.to(device, non_blocking=True).float()
                interf = interf.to(device, non_blocking=True).float()
                optimizer.zero_grad(set_to_none=True)
                if args.model_type == "peak-gated":
                    pred, aux = model(interf, return_aux=True)
                    loss, metrics = peak_gated_restoration_loss(
                        pred,
                        raw,
                        interf,
                        aux["gate_logits"],
                        loss_weights,
                    )
                else:
                    pred = model(interf)
                    loss, metrics = restoration_loss(pred, raw, interf, loss_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_metrics.append(metrics)
                if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                    break

            eval_metrics = evaluate(model, eval_loader, device, loss_weights)
            latency = measure_latency(
                model,
                next(iter(eval_loader))[1],
                device,
                warmup=args.latency_warmup,
                iters=args.latency_iters,
            )
            record = {
                "epoch": epoch,
                "train": aggregate(train_metrics),
                "eval": eval_metrics,
                "latency": latency,
            }
            metrics_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            metrics_file.flush()
            print(json.dumps(record, indent=2, ensure_ascii=False))

            eval_mse = eval_metrics.get("pred_mse", float("inf"))
            if eval_mse < best_eval_mse:
                best_eval_mse = eval_mse
                torch.save(
                    {
                        "model": model.state_dict(),
                        "args": vars(args),
                        "epoch": epoch,
                        "eval": eval_metrics,
                    },
                    work_dir / "best.pt",
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
