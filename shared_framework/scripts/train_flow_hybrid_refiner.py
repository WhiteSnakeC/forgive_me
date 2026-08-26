#!/usr/bin/env python3
"""Train a lightweight learned refiner on top of the fixed Flow hybrid teacher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import LossWeights, ResidualSpectrogramUNet, restoration_loss
from scripts.eval_residual_baseline import StftParams
from scripts.make_dataset_split import load_indices
from scripts.train_flow_hybrid_student import FlowHybridTeacher, build_teacher
from scripts.train_peak_aware_student import maybe_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--line-gate-checkpoint", default=None)
    parser.add_argument("--line-gate-base-channels", type=int, default=None)
    parser.add_argument("--line-gate-threshold", type=float, default=None)
    parser.add_argument("--line-gate-temperature", type=float, default=1.0)
    parser.add_argument("--line-continuity-floor-ratio", type=float, default=0.0)
    parser.add_argument("--line-continuity-floor-quantile", type=float, default=0.75)
    parser.add_argument("--line-continuity-floor-source", choices=("pred", "peak"), default="pred")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--train-indices", default=None)
    parser.add_argument("--eval-indices", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--background-nfe", type=int, default=4)
    parser.add_argument("--peak-nfe", type=int, default=2)
    parser.add_argument("--gate-mode", choices=("line", "pixel", "hybrid"), default="line")
    parser.add_argument("--gate-source", choices=("interf", "background", "peak", "difference"), default="peak")
    parser.add_argument("--freq-quantile", type=float, default=0.975)
    parser.add_argument("--pixel-quantile", type=float, default=0.995)
    parser.add_argument("--freq-radius", type=int, default=0)
    parser.add_argument("--blend-alpha", type=float, default=1.25)
    parser.add_argument("--loss-raw-focus", type=float, default=6.0)
    parser.add_argument("--loss-residual-focus", type=float, default=2.0)
    parser.add_argument("--loss-interference-suppression", type=float, default=0.05)
    parser.add_argument("--loss-peak-focus", type=float, default=10.0)
    parser.add_argument("--loss-peak-quantile", type=float, default=0.975)
    parser.add_argument("--loss-peak-mag-l1", type=float, default=1.0)
    parser.add_argument("--loss-line-focus", type=float, default=4.0)
    parser.add_argument("--loss-line-freq-quantile", type=float, default=0.975)
    parser.add_argument("--loss-line-false-positive", type=float, default=0.5)
    parser.add_argument("--loss-teacher-reg", type=float, default=0.05)
    parser.add_argument("--loss-time-domain-weight", type=float, default=0.0)
    parser.add_argument("--loss-range-abs-weight", type=float, default=0.0)
    parser.add_argument(
        "--best-metric",
        choices=("pred_mse", "time_domain_nrmse", "range_abs_nrmse", "loss"),
        default="pred_mse",
    )
    parser.add_argument("--refine-region", choices=("all", "outside-line"), default="all")
    parser.add_argument("--refine-gate-threshold", type=float, default=0.3)
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=50)
    return parser.parse_args()


def build_refiner_model(base_channels: int) -> ResidualSpectrogramUNet:
    model = ResidualSpectrogramUNet(
        in_channels=4,
        out_channels=2,
        base_channels=base_channels,
        add_input_residual=True,
    )
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)
    return model


def make_refiner_input(teacher_pred: torch.Tensor, interf: torch.Tensor) -> torch.Tensor:
    return torch.cat([teacher_pred, interf], dim=1)


def torch_phase_correction(params: StftParams, device: torch.device) -> torch.Tensor:
    freqs = torch.fft.fftshift(torch.fft.fftfreq(params.nfft, device=device)) * params.nfft
    offset = (params.nfft - params.nperseg) / 2.0
    phase = torch.exp(1j * 2.0 * torch.pi * freqs * offset / params.nfft)
    return phase[:, None].to(torch.complex64)


def batch_istft_from_stft_stack(
    stft_stack: torch.Tensor,
    scale: torch.Tensor,
    params: StftParams,
    *,
    length: int = 1024,
) -> torch.Tensor:
    if scale.ndim == 0:
        scale = scale[None]
    pred = stft_stack.to(torch.float32) * scale.to(torch.float32).view(-1, 1, 1, 1)
    pred_complex = torch.complex(pred[:, 0], pred[:, 1])
    phase = torch_phase_correction(params, pred_complex.device)
    window = torch.hann_window(params.nperseg, periodic=True, device=pred_complex.device)
    torch_stft = pred_complex / phase
    torch_stft = torch_stft * window.sum().to(torch_stft.dtype)
    torch_stft = torch.fft.ifftshift(torch_stft, dim=1)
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


def normalized_l2_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    error = torch.linalg.vector_norm(pred - target, dim=1)
    denom = torch.linalg.vector_norm(target, dim=1).clamp_min(eps)
    return torch.mean(error / denom)


def time_range_losses(
    pred: torch.Tensor,
    raw: torch.Tensor,
    scale: torch.Tensor,
    params: StftParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_time = batch_istft_from_stft_stack(pred, scale, params)
    raw_time = batch_istft_from_stft_stack(raw, scale, params)
    time_nrmse = normalized_l2_error(pred_time, raw_time)
    pred_range = torch.abs(torch.fft.fftshift(torch.fft.fft(pred_time, dim=1) / pred_time.shape[1], dim=1))
    raw_range = torch.abs(torch.fft.fftshift(torch.fft.fft(raw_time, dim=1) / raw_time.shape[1], dim=1))
    half = pred_range.shape[1] // 2
    range_abs_nrmse = normalized_l2_error(pred_range[:, half:], raw_range[:, half:])
    return time_nrmse, range_abs_nrmse


def predict_refined(
    refiner: torch.nn.Module,
    teacher: FlowHybridTeacher,
    interf: torch.Tensor,
    *,
    refine_region: str = "all",
    refine_gate_threshold: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    teacher_pred, _, _, gate = teacher.predict_components(interf)
    raw_pred = refiner(make_refiner_input(teacher_pred, interf))
    if refine_region == "all":
        pred = raw_pred
    elif refine_region == "outside-line":
        line_mask = (gate[:, :1] >= refine_gate_threshold).to(raw_pred.dtype).expand_as(raw_pred)
        pred = teacher_pred + (raw_pred - teacher_pred) * (1.0 - line_mask)
    else:
        raise ValueError(f"unknown refine region: {refine_region}")
    return pred, teacher_pred


def aggregate(metrics: Iterable[dict[str, float]]) -> dict[str, float]:
    values = list(metrics)
    if not values:
        return {}
    return {key: sum(item[key] for item in values) / len(values) for key in values[0]}


def evaluate(
    refiner: torch.nn.Module,
    teacher: FlowHybridTeacher,
    loader: DataLoader,
    device: torch.device,
    loss_weights: LossWeights,
    teacher_reg: float,
    refine_region: str,
    refine_gate_threshold: float,
    time_domain_weight: float = 0.0,
    range_abs_weight: float = 0.0,
) -> dict[str, float]:
    refiner.eval()
    records: list[dict[str, float]] = []
    params = StftParams()
    with torch.no_grad():
        for raw, interf, scale in loader:
            raw = raw.to(device, non_blocking=True).float()
            interf = interf.to(device, non_blocking=True).float()
            scale = scale.to(device, non_blocking=True).float()
            pred, teacher_pred = predict_refined(
                refiner,
                teacher,
                interf,
                refine_region=refine_region,
                refine_gate_threshold=refine_gate_threshold,
            )
            loss, metrics = restoration_loss(pred, raw, interf, loss_weights)
            teacher_loss, teacher_metrics = restoration_loss(teacher_pred, raw, interf, loss_weights)
            correction_l1 = torch.mean(torch.abs(pred - teacher_pred))
            total = loss + teacher_reg * correction_l1
            time_nrmse, range_abs_nrmse = time_range_losses(pred, raw, scale, params)
            total = total + time_domain_weight * time_nrmse + range_abs_weight * range_abs_nrmse
            metrics["loss"] = float(total.detach().cpu())
            metrics["loss_teacher_reg"] = float(correction_l1.detach().cpu())
            metrics["time_domain_nrmse"] = float(time_nrmse.detach().cpu())
            metrics["range_abs_nrmse"] = float(range_abs_nrmse.detach().cpu())
            metrics["teacher_loss"] = float(teacher_loss.detach().cpu())
            metrics["teacher_pred_mse"] = teacher_metrics["pred_mse"]
            metrics["correction_mse"] = float(F.mse_loss(pred, teacher_pred).detach().cpu())
            records.append(metrics)
    return aggregate(records)


def measure_latency(
    refiner: torch.nn.Module,
    teacher: FlowHybridTeacher,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
    refine_region: str,
    refine_gate_threshold: float,
) -> dict[str, float]:
    refiner.eval()
    sample = sample[:1].to(device).float()
    with torch.no_grad():
        for _ in range(warmup):
            _ = predict_refined(
                refiner,
                teacher,
                sample,
                refine_region=refine_region,
                refine_gate_threshold=refine_gate_threshold,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(iters):
            start = time.perf_counter()
            _ = predict_refined(
                refiner,
                teacher,
                sample,
                refine_region=refine_region,
                refine_gate_threshold=refine_gate_threshold,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    values = torch.tensor(timings)
    return {
        "latency_ms_mean": float(values.mean()),
        "latency_ms_p50": float(values.quantile(0.50)),
        "latency_ms_p95": float(values.quantile(0.95)),
    }


def load_refiner_checkpoint(refiner: torch.nn.Module, path: str | None, device: torch.device) -> int:
    if path is None:
        return 0
    checkpoint = torch.load(path, map_location=device)
    refiner.load_state_dict(checkpoint["model"])
    return int(checkpoint.get("epoch", 0))


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train_dataset = maybe_subset(
        CachedStftDataset(args.train_cache, return_scale=True),
        args.max_train_samples,
        indices=load_indices(args.train_indices, "train_indices") if args.train_indices else None,
    )
    eval_dataset = maybe_subset(
        CachedStftDataset(args.eval_cache, return_scale=True),
        args.max_eval_samples,
        indices=load_indices(args.eval_indices, "eval_indices") if args.eval_indices else None,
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
    teacher = build_teacher(args, device)
    refiner = build_refiner_model(args.base_channels).to(device)
    start_epoch = load_refiner_checkpoint(refiner, args.init_checkpoint, device)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr)
    loss_weights = LossWeights(
        raw_focus=args.loss_raw_focus,
        residual_focus=args.loss_residual_focus,
        interference_suppression=args.loss_interference_suppression,
        peak_focus=args.loss_peak_focus,
        peak_quantile=args.loss_peak_quantile,
        peak_mag_l1=args.loss_peak_mag_l1,
        line_focus=args.loss_line_focus,
        line_freq_quantile=args.loss_line_freq_quantile,
        line_false_positive=args.loss_line_false_positive,
    )
    best_eval = float("inf")
    stft_params = StftParams()
    with (work_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs + 1):
            refiner.train()
            train_records: list[dict[str, float]] = []
            for step, (raw, interf, scale) in enumerate(train_loader, start=1):
                raw = raw.to(device, non_blocking=True).float()
                interf = interf.to(device, non_blocking=True).float()
                scale = scale.to(device, non_blocking=True).float()
                with torch.no_grad():
                    teacher_pred, _, _, gate = teacher.predict_components(interf)
                raw_pred = refiner(make_refiner_input(teacher_pred, interf))
                if args.refine_region == "outside-line":
                    line_mask = (gate[:, :1] >= args.refine_gate_threshold).to(raw_pred.dtype).expand_as(raw_pred)
                    pred = teacher_pred + (raw_pred - teacher_pred) * (1.0 - line_mask)
                else:
                    pred = raw_pred
                loss, metrics = restoration_loss(pred, raw, interf, loss_weights)
                correction_l1 = torch.mean(torch.abs(pred - teacher_pred))
                loss = loss + args.loss_teacher_reg * correction_l1
                if args.loss_time_domain_weight > 0.0 or args.loss_range_abs_weight > 0.0:
                    time_nrmse, range_abs_nrmse = time_range_losses(pred, raw, scale, stft_params)
                    loss = (
                        loss
                        + args.loss_time_domain_weight * time_nrmse
                        + args.loss_range_abs_weight * range_abs_nrmse
                    )
                    metrics["time_domain_nrmse"] = float(time_nrmse.detach().cpu())
                    metrics["range_abs_nrmse"] = float(range_abs_nrmse.detach().cpu())
                metrics["loss"] = float(loss.detach().cpu())
                metrics["loss_teacher_reg"] = float(correction_l1.detach().cpu())
                metrics["teacher_pred_mse"] = float(F.mse_loss(teacher_pred, raw).detach().cpu())
                metrics["correction_mse"] = float(F.mse_loss(pred, teacher_pred).detach().cpu())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
                optimizer.step()
                train_records.append(metrics)
                if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                    break
            eval_metrics = evaluate(
                refiner,
                teacher,
                eval_loader,
                device,
                loss_weights,
                args.loss_teacher_reg,
                args.refine_region,
                args.refine_gate_threshold,
                args.loss_time_domain_weight,
                args.loss_range_abs_weight,
            )
            latency = measure_latency(
                refiner,
                teacher,
                next(iter(eval_loader))[1],
                device,
                args.latency_warmup,
                args.latency_iters,
                args.refine_region,
                args.refine_gate_threshold,
            )
            record = {
                "epoch": start_epoch + epoch,
                "train": aggregate(train_records),
                "eval": eval_metrics,
                "latency": latency,
            }
            print(json.dumps(record, indent=2, ensure_ascii=False))
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            eval_mse = eval_metrics.get(args.best_metric, float("inf"))
            checkpoint_payload = {
                "model": refiner.state_dict(),
                "args": {**vars(args), "model_type": "flow-hybrid-refiner"},
                "epoch": start_epoch + epoch,
                "eval": eval_metrics,
            }
            torch.save(checkpoint_payload, work_dir / "last.pt")
            if eval_mse < best_eval:
                best_eval = eval_mse
                checkpoint_payload["best_metric"] = args.best_metric
                checkpoint_payload["best_value"] = best_eval
                torch.save(checkpoint_payload, work_dir / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
