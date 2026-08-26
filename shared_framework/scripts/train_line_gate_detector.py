#!/usr/bin/env python3
"""Train a lightweight target-line gate on frozen Flow teacher outputs."""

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
from ImageGeneration.baselines.residual_unet import (
    detector_logits_to_gate,
    line_gate_detector_features,
    line_gate_detector_loss,
    line_mask_frequency_target,
    make_line_gate_detector,
)
from scripts.eval_flow_peak_blend import blend_predictions, load_flow_model
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics
from scripts.make_dataset_split import load_indices
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--detector-type", choices=("conv2d", "fast1d"), default="conv2d")
    parser.add_argument("--train-indices", default=None)
    parser.add_argument("--eval-indices", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--background-nfe", type=int, default=4)
    parser.add_argument("--peak-nfe", type=int, default=2)
    parser.add_argument("--line-freq-quantile", type=float, default=0.985)
    parser.add_argument("--blend-alpha", type=float, default=1.25)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--focal-weight", type=float, default=1.0)
    parser.add_argument("--tversky-weight", type=float, default=0.5)
    parser.add_argument("--count-weight", type=float, default=0.05)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--tversky-alpha", type=float, default=0.3)
    parser.add_argument("--tversky-beta", type=float, default=0.7)
    parser.add_argument("--tversky-gamma", type=float, default=1.0)
    parser.add_argument("--best-metric", default="pred_line_target_bin_f1")
    parser.add_argument("--maximize-best", action="store_true", default=True)
    return parser.parse_args()


def maybe_subset(
    dataset: CachedStftDataset,
    indices_path: str | None,
    key: str,
    limit: int | None,
):
    if indices_path is not None:
        indices = load_indices(indices_path, key)
        return Subset(dataset, indices if limit is None else indices[:limit])
    if limit is not None:
        return Subset(dataset, range(min(limit, len(dataset))))
    return dataset


def line_classification_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    pred = torch.sigmoid(logits) >= threshold
    truth = target >= 0.5
    true_positive = torch.logical_and(pred, truth).sum().float()
    false_positive = torch.logical_and(pred, ~truth).sum().float()
    false_negative = torch.logical_and(~pred, truth).sum().float()
    precision = true_positive / (true_positive + false_positive).clamp_min(1.0)
    recall = true_positive / (true_positive + false_negative).clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
    count_mae = torch.mean(torch.abs(pred.sum(dim=(1, 2, 3)).float() - truth.sum(dim=(1, 2, 3)).float()))
    return {
        "line_gate_precision": float(precision.detach().cpu()),
        "line_gate_recall": float(recall.detach().cpu()),
        "line_gate_f1": float(f1.detach().cpu()),
        "line_gate_count_mae": float(count_mae.detach().cpu()),
        "line_gate_fraction": float(pred.float().mean().detach().cpu()),
    }


class FrozenFlowPair:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.background_model = load_flow_model(Path(args.background_checkpoint), device)
        self.peak_model = load_flow_model(Path(args.peak_checkpoint), device)
        self.background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
        self.peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
        self.background_nfe = args.background_nfe
        self.peak_nfe = args.peak_nfe

    @torch.no_grad()
    def predict(self, interf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        background_anchor = make_anchor(self.background_anchor_model, interf)
        peak_anchor = make_anchor(self.peak_anchor_model, interf)
        background = flow_sample(self.background_model, background_anchor, self.background_nfe)
        peak = flow_sample(self.peak_model, peak_anchor, self.peak_nfe)
        return background.detach(), peak.detach()


def evaluate(
    detector: torch.nn.Module,
    teacher: FrozenFlowPair,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    detector.eval()
    params = StftParams()
    restore_metrics: list[dict[str, float]] = []
    line_metrics: list[dict[str, float]] = []
    loss_metrics: list[dict[str, float]] = []
    with torch.no_grad():
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            background, peak = teacher.predict(interf)
            logits = detector(line_gate_detector_features(interf, background, peak))
            target = line_mask_frequency_target(raw, args.line_freq_quantile)
            loss, metrics = line_gate_detector_loss(
                logits,
                target,
                focal_weight=args.focal_weight,
                tversky_weight=args.tversky_weight,
                count_weight=args.count_weight,
                focal_alpha=args.focal_alpha,
                focal_gamma=args.focal_gamma,
                tversky_alpha=args.tversky_alpha,
                tversky_beta=args.tversky_beta,
                tversky_gamma=args.tversky_gamma,
            )
            metrics["loss"] = float(loss.detach().cpu())
            loss_metrics.append(metrics)
            line_metrics.append(line_classification_metrics(logits, target))
            gate = detector_logits_to_gate(
                logits,
                width=interf.shape[-1],
                threshold=args.gate_threshold,
                temperature=args.gate_temperature,
            )
            pred = blend_predictions(background, peak, gate, args.blend_alpha)
            for batch_index in range(raw.shape[0]):
                scalar = float(scale[batch_index])
                raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                restore_metrics.append(complex_metrics(pred_np, raw_np, interf_np, params))
    return {
        "loss_metrics": aggregate(loss_metrics),
        "line_gate_metrics": aggregate(line_metrics),
        "restore_metrics": aggregate(restore_metrics),
    }


def is_better(value: float, best_value: float | None, maximize: bool) -> bool:
    if best_value is None:
        return True
    return value > best_value if maximize else value < best_value


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train_dataset = maybe_subset(
        CachedStftDataset(args.train_cache, return_scale=True),
        args.train_indices,
        "train_indices",
        args.max_train_samples,
    )
    eval_dataset = maybe_subset(
        CachedStftDataset(args.eval_cache, return_scale=True),
        args.eval_indices,
        "eval_indices",
        args.max_eval_samples,
    )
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
    teacher = FrozenFlowPair(args, device)
    detector = make_line_gate_detector(args.detector_type, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr)
    best_value: float | None = None
    history_path = work_dir / "metrics.jsonl"

    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            detector.train()
            train_records: list[dict[str, float]] = []
            for raw, interf, _scale in train_loader:
                raw = raw.to(device).float()
                interf = interf.to(device).float()
                with torch.no_grad():
                    background, peak = teacher.predict(interf)
                logits = detector(line_gate_detector_features(interf, background, peak))
                target = line_mask_frequency_target(raw, args.line_freq_quantile)
                loss, metrics = line_gate_detector_loss(
                    logits,
                    target,
                    focal_weight=args.focal_weight,
                    tversky_weight=args.tversky_weight,
                    count_weight=args.count_weight,
                    focal_alpha=args.focal_alpha,
                    focal_gamma=args.focal_gamma,
                    tversky_alpha=args.tversky_alpha,
                    tversky_beta=args.tversky_beta,
                    tversky_gamma=args.tversky_gamma,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(detector.parameters(), 1.0)
                optimizer.step()
                train_records.append(metrics)

            eval_payload = evaluate(detector, teacher, eval_loader, args, device)
            restore_metrics = eval_payload["restore_metrics"]
            current = float(restore_metrics[args.best_metric])
            record: dict[str, Any] = {
                "epoch": epoch,
                "train": aggregate(train_records),
                "eval": eval_payload,
                "best_metric": args.best_metric,
                "best_metric_value": current,
            }
            history.write(json.dumps(record, ensure_ascii=False) + "\n")
            history.flush()
            checkpoint = {
                "model": detector.state_dict(),
                "epoch": epoch,
                "args": vars(args),
                "eval": eval_payload,
            }
            torch.save(checkpoint, work_dir / "last.pt")
            if is_better(current, best_value, args.maximize_best):
                best_value = current
                torch.save(checkpoint, work_dir / "best.pt")
            print(json.dumps(record, ensure_ascii=False), flush=True)

    summary = {
        "work_dir": str(work_dir),
        "best_metric": args.best_metric,
        "best_metric_value": best_value,
        "args": vars(args),
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
