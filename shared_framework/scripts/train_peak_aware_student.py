#!/usr/bin/env python3
"""Train a one-step peak-aware student from a Conditional Flow teacher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import (
    ConditionalVelocityUNet,
    LossWeights,
    PeakGatedSpectrogramUNet,
    conditional_velocity_has_line_aux_state,
    conditional_velocity_positive_channels_from_state_dict,
    complex_magnitude,
    normalized_map,
    raw_peak_mask,
    raw_persistent_line_mask,
    restoration_loss,
)
from scripts.make_dataset_split import load_indices
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


@dataclass(frozen=True)
class StudentLossWeights:
    teacher_background: float = 1.0
    interference_background: float = 4.0
    raw_peak_complex: float = 6.0
    peak_mag: float = 3.0
    global_raw: float = 0.15
    gate_bce: float = 0.2
    background_branch: float = 0.0
    peak_branch: float = 0.0
    gate_nonpeak: float = 0.0
    peak_branch_background: float = 0.0
    peak_quantile: float = 0.985
    peak_mask_mode: str = "pixel"
    line_freq_quantile: float = 0.985


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--anchor-checkpoint", required=True)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--teacher-base-channels", type=int, default=None)
    parser.add_argument("--anchor-base-channels", type=int, default=None)
    parser.add_argument("--teacher-nfe", type=int, default=4)
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--eval-start-index", type=int, default=0)
    parser.add_argument("--train-indices", default=None)
    parser.add_argument("--eval-indices", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=50)
    parser.add_argument("--loss-teacher-background", type=float, default=1.0)
    parser.add_argument("--loss-interference-background", type=float, default=4.0)
    parser.add_argument("--loss-raw-peak-complex", type=float, default=6.0)
    parser.add_argument("--loss-peak-mag", type=float, default=3.0)
    parser.add_argument("--loss-global-raw", type=float, default=0.15)
    parser.add_argument("--loss-gate-bce", type=float, default=0.2)
    parser.add_argument("--loss-background-branch", type=float, default=1.0)
    parser.add_argument("--loss-peak-branch", type=float, default=1.0)
    parser.add_argument("--loss-gate-nonpeak", type=float, default=0.0)
    parser.add_argument("--loss-peak-branch-background", type=float, default=0.0)
    parser.add_argument("--loss-peak-quantile", type=float, default=0.985)
    parser.add_argument("--peak-mask-mode", choices=("pixel", "line", "hybrid"), default="pixel")
    parser.add_argument("--line-freq-quantile", type=float, default=0.985)
    return parser.parse_args()


def subset_range(length: int, start: int = 0, limit: int | None = None) -> list[int]:
    if start < 0:
        raise ValueError("start must be non-negative")
    if start >= length:
        return []
    stop = length if limit is None else min(length, start + limit)
    return list(range(start, stop))


def maybe_subset(
    dataset: CachedStftDataset,
    limit: int | None,
    start: int = 0,
    indices: list[int] | None = None,
):
    if indices is not None:
        selected = indices if limit is None else indices[:limit]
        return Subset(dataset, selected)
    if start == 0 and (limit is None or limit >= len(dataset)):
        return dataset
    return Subset(dataset, subset_range(len(dataset), start, limit))


def load_teacher_model(path: str, base_channels: int | None, device: torch.device) -> ConditionalVelocityUNet:
    checkpoint = torch.load(path, map_location=device)
    channels = base_channels or int(checkpoint.get("args", {}).get("base_channels", 32))
    positive_channels = conditional_velocity_positive_channels_from_state_dict(checkpoint["model"])
    line_aux = conditional_velocity_has_line_aux_state(checkpoint["model"])
    model = ConditionalVelocityUNet(
        base_channels=channels,
        positive_condition_channels=positive_channels,
        line_aux=line_aux,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def make_peak_mask(
    raw: torch.Tensor,
    peak_quantile: float = 0.985,
    peak_mask_mode: str = "pixel",
    line_freq_quantile: float = 0.985,
) -> torch.Tensor:
    pixel_mask = raw_peak_mask(raw, peak_quantile)
    if peak_mask_mode == "pixel":
        return pixel_mask
    line_mask = raw_persistent_line_mask(raw, line_freq_quantile)
    if peak_mask_mode == "line":
        return line_mask
    if peak_mask_mode == "hybrid":
        return torch.maximum(pixel_mask, line_mask)
    raise ValueError(f"unknown peak mask mode: {peak_mask_mode}")


def build_peak_aware_target(
    raw: torch.Tensor,
    teacher_pred: torch.Tensor,
    peak_quantile: float = 0.985,
    peak_mask_mode: str = "pixel",
    line_freq_quantile: float = 0.985,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = make_peak_mask(raw, peak_quantile, peak_mask_mode, line_freq_quantile)
    target = teacher_pred * (1.0 - mask) + raw * mask
    return target, mask


def masked_l1(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand(-1, values.shape[1], -1, -1)
    denominator = mask.sum().clamp_min(1.0)
    return torch.sum(torch.abs(values) * mask) / denominator


def interference_background_weight(
    raw: torch.Tensor,
    interf: torch.Tensor,
    background_mask: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    excess = torch.relu(complex_magnitude(interf) - complex_magnitude(raw))
    excess = normalized_map(excess)[:, None, :, :]
    return background_mask * (1.0 + strength * excess)


def balanced_gate_bce(gate_logits: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(gate_logits, peak_mask, reduction="none")
    positive = peak_mask
    negative = 1.0 - peak_mask
    positive_loss = torch.sum(bce * positive) / positive.sum().clamp_min(1.0)
    negative_loss = torch.sum(bce * negative) / negative.sum().clamp_min(1.0)
    return 0.5 * (positive_loss + negative_loss)


def student_distillation_loss(
    pred: torch.Tensor,
    raw: torch.Tensor,
    interf: torch.Tensor,
    teacher_pred: torch.Tensor,
    gate_logits: torch.Tensor,
    weights: StudentLossWeights,
    background_residual: torch.Tensor | None = None,
    peak_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, peak_mask = build_peak_aware_target(
        raw,
        teacher_pred,
        weights.peak_quantile,
        weights.peak_mask_mode,
        weights.line_freq_quantile,
    )
    background_mask = 1.0 - peak_mask
    teacher_weight = interference_background_weight(
        raw,
        interf,
        background_mask,
        weights.interference_background,
    )
    teacher_background = masked_l1(pred - teacher_pred, teacher_weight)
    raw_peak_complex = masked_l1(pred - raw, peak_mask)
    pred_mag = complex_magnitude(pred)
    raw_mag = complex_magnitude(raw)
    peak_mag = masked_l1(pred_mag[:, None] - raw_mag[:, None], peak_mask)
    gate_bce = balanced_gate_bce(gate_logits, peak_mask)
    gate = torch.sigmoid(gate_logits)
    gate_nonpeak = masked_l1(gate, background_mask)
    zero = pred.sum() * 0.0
    background_branch = zero
    peak_branch = zero
    peak_branch_background = zero
    if background_residual is not None:
        background_pred = interf + background_residual
        background_branch = masked_l1(background_pred - teacher_pred, teacher_weight)
    if peak_residual is not None:
        peak_target = raw - teacher_pred
        peak_branch = masked_l1(peak_residual - peak_target, peak_mask)
        peak_branch_background = masked_l1(peak_residual, background_mask)
    global_loss, global_metrics = restoration_loss(
        pred,
        raw,
        interf,
        LossWeights(
            raw_focus=4.0,
            residual_focus=1.5,
            interference_suppression=0.1,
            peak_focus=0.0,
            peak_quantile=weights.peak_quantile,
            peak_mag_l1=0.0,
        ),
    )
    total = (
        weights.teacher_background * teacher_background
        + weights.raw_peak_complex * raw_peak_complex
        + weights.peak_mag * peak_mag
        + weights.global_raw * global_loss
        + weights.gate_bce * gate_bce
        + weights.background_branch * background_branch
        + weights.peak_branch * peak_branch
        + weights.gate_nonpeak * gate_nonpeak
        + weights.peak_branch_background * peak_branch_background
    )
    metrics = {
        "loss": float(total.detach().cpu()),
        "loss_teacher_background": float(teacher_background.detach().cpu()),
        "loss_interference_background_weight": float(teacher_weight.mean().detach().cpu()),
        "loss_raw_peak_complex": float(raw_peak_complex.detach().cpu()),
        "loss_peak_mag": float(peak_mag.detach().cpu()),
        "loss_gate_bce": float(gate_bce.detach().cpu()),
        "loss_gate_nonpeak": float(gate_nonpeak.detach().cpu()),
        "loss_background_branch": float(background_branch.detach().cpu()),
        "loss_peak_branch": float(peak_branch.detach().cpu()),
        "loss_peak_branch_background": float(peak_branch_background.detach().cpu()),
        "loss_global_raw": float(global_loss.detach().cpu()),
        "pred_mse": global_metrics["pred_mse"],
        "input_mse": global_metrics["input_mse"],
    }
    return total, metrics


def aggregate(metrics: Iterable[dict[str, float]]) -> dict[str, float]:
    values = list(metrics)
    if not values:
        return {}
    return {key: sum(item[key] for item in values) / len(values) for key in values[0]}


def make_teacher_prediction(
    teacher: ConditionalVelocityUNet,
    anchor_model: torch.nn.Module,
    interf: torch.Tensor,
    nfe: int,
) -> torch.Tensor:
    anchor = make_anchor(anchor_model, interf)
    return flow_sample(teacher, anchor, nfe).detach()


def evaluate(
    student: PeakGatedSpectrogramUNet,
    teacher: ConditionalVelocityUNet,
    anchor_model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    teacher_nfe: int,
    loss_weights: StudentLossWeights,
) -> dict[str, float]:
    student.eval()
    records = []
    with torch.no_grad():
        for raw, interf in loader:
            raw = raw.to(device, non_blocking=True).float()
            interf = interf.to(device, non_blocking=True).float()
            teacher_pred = make_teacher_prediction(teacher, anchor_model, interf, teacher_nfe)
            pred, aux = student(interf, return_aux=True)
            _, metrics = student_distillation_loss(
                pred,
                raw,
                interf,
                teacher_pred,
                aux["gate_logits"],
                loss_weights,
                background_residual=aux["background_residual"],
                peak_residual=aux["peak_residual"],
            )
            _, raw_metrics = restoration_loss(pred, raw, interf)
            metrics["raw_restoration_loss"] = raw_metrics["loss"]
            records.append(metrics)
    return aggregate(records)


def measure_latency(
    model: PeakGatedSpectrogramUNet,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    model.eval()
    sample = sample[:1].to(device).float()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(iters):
            start = time.perf_counter()
            _ = model(sample)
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
    train_dataset = maybe_subset(
        CachedStftDataset(args.train_cache),
        args.max_train_samples,
        args.train_start_index,
        load_indices(args.train_indices, "train_indices") if args.train_indices else None,
    )
    eval_dataset = maybe_subset(
        CachedStftDataset(args.eval_cache),
        args.max_eval_samples,
        args.eval_start_index,
        load_indices(args.eval_indices, "eval_indices") if args.eval_indices else None,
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

    student = PeakGatedSpectrogramUNet(base_channels=args.base_channels).to(device)
    if args.init_checkpoint is not None:
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        student.load_state_dict(init_checkpoint["model"])
    teacher = load_teacher_model(args.teacher_checkpoint, args.teacher_base_channels, device)
    anchor_model = load_anchor_model(args.anchor_checkpoint, args.anchor_base_channels, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    loss_weights = StudentLossWeights(
        teacher_background=args.loss_teacher_background,
        interference_background=args.loss_interference_background,
        raw_peak_complex=args.loss_raw_peak_complex,
        peak_mag=args.loss_peak_mag,
        global_raw=args.loss_global_raw,
        gate_bce=args.loss_gate_bce,
        background_branch=args.loss_background_branch,
        peak_branch=args.loss_peak_branch,
        gate_nonpeak=args.loss_gate_nonpeak,
        peak_branch_background=args.loss_peak_branch_background,
        peak_quantile=args.loss_peak_quantile,
        peak_mask_mode=args.peak_mask_mode,
        line_freq_quantile=args.line_freq_quantile,
    )
    best_eval = float("inf")

    with (work_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs + 1):
            student.train()
            train_records = []
            for step, (raw, interf) in enumerate(train_loader, start=1):
                raw = raw.to(device, non_blocking=True).float()
                interf = interf.to(device, non_blocking=True).float()
                with torch.no_grad():
                    teacher_pred = make_teacher_prediction(teacher, anchor_model, interf, args.teacher_nfe)
                optimizer.zero_grad(set_to_none=True)
                pred, aux = student(interf, return_aux=True)
                loss, metrics = student_distillation_loss(
                    pred,
                    raw,
                    interf,
                    teacher_pred,
                    aux["gate_logits"],
                    loss_weights,
                    background_residual=aux["background_residual"],
                    peak_residual=aux["peak_residual"],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                train_records.append(metrics)
                if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                    break

            eval_metrics = evaluate(
                student,
                teacher,
                anchor_model,
                eval_loader,
                device,
                args.teacher_nfe,
                loss_weights,
            )
            latency = measure_latency(
                student,
                next(iter(eval_loader))[1],
                device,
                args.latency_warmup,
                args.latency_iters,
            )
            record = {
                "epoch": epoch,
                "train": aggregate(train_records),
                "eval": eval_metrics,
                "latency": latency,
                "teacher_checkpoint": args.teacher_checkpoint,
                "anchor_checkpoint": args.anchor_checkpoint,
                "init_checkpoint": args.init_checkpoint,
                "teacher_nfe": args.teacher_nfe,
                "loss_weights": asdict(loss_weights),
            }
            print(json.dumps(record, indent=2, ensure_ascii=False))
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            eval_loss = eval_metrics.get("loss", float("inf"))
            if eval_loss < best_eval:
                best_eval = eval_loss
                saved_args = vars(args).copy()
                saved_args["model_type"] = "peak-gated"
                torch.save(
                    {
                        "model": student.state_dict(),
                        "args": saved_args,
                        "epoch": epoch,
                        "eval": eval_metrics,
                    },
                    work_dir / "best.pt",
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
