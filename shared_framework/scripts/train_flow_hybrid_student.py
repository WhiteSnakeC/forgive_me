#!/usr/bin/env python3
"""Train a one-step peak-gated student from the fixed Flow hybrid teacher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from ImageGeneration.baselines.residual_unet import (
    PeakGatedSpectrogramUNet,
    apply_line_continuity_floor,
    detector_logits_to_gate,
    line_gate_detector_features,
    restoration_loss,
)
from scripts.eval_flow_peak_blend import (
    blend_predictions,
    load_line_gate_model,
    load_flow_model,
    make_peak_gate,
    select_gate_source,
)
from scripts.make_dataset_split import load_indices
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor
from scripts.train_peak_aware_student import StudentLossWeights, aggregate, maybe_subset, student_distillation_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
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
    parser.add_argument("--blend-alpha", type=float, default=1.2)
    parser.add_argument("--line-gate-checkpoint", default=None)
    parser.add_argument("--line-gate-base-channels", type=int, default=None)
    parser.add_argument("--line-gate-threshold", type=float, default=None)
    parser.add_argument("--line-gate-temperature", type=float, default=1.0)
    parser.add_argument("--line-continuity-floor-ratio", type=float, default=0.0)
    parser.add_argument("--line-continuity-floor-quantile", type=float, default=0.75)
    parser.add_argument("--line-continuity-floor-source", choices=("pred", "peak"), default="pred")
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=50)
    parser.add_argument("--loss-teacher-background", type=float, default=4.0)
    parser.add_argument("--loss-interference-background", type=float, default=4.0)
    parser.add_argument("--loss-raw-peak-complex", type=float, default=10.0)
    parser.add_argument("--loss-peak-mag", type=float, default=6.0)
    parser.add_argument("--loss-global-raw", type=float, default=0.25)
    parser.add_argument("--loss-gate-bce", type=float, default=0.5)
    parser.add_argument("--loss-background-branch", type=float, default=1.0)
    parser.add_argument("--loss-peak-branch", type=float, default=1.0)
    parser.add_argument("--loss-gate-nonpeak", type=float, default=0.1)
    parser.add_argument("--loss-peak-branch-background", type=float, default=0.1)
    parser.add_argument("--loss-peak-quantile", type=float, default=0.975)
    parser.add_argument("--peak-mask-mode", choices=("pixel", "line", "hybrid"), default="line")
    parser.add_argument("--line-freq-quantile", type=float, default=0.975)
    return parser.parse_args()


class FlowHybridTeacher:
    def __init__(
        self,
        *,
        background_model: torch.nn.Module,
        peak_model: torch.nn.Module,
        background_anchor_model: torch.nn.Module | None,
        peak_anchor_model: torch.nn.Module | None,
        background_nfe: int,
        peak_nfe: int,
        gate_mode: str,
        gate_source: str,
        freq_quantile: float,
        pixel_quantile: float,
        freq_radius: int,
        blend_alpha: float,
        line_gate_model: torch.nn.Module | None = None,
        line_gate_threshold: float | None = None,
        line_gate_temperature: float = 1.0,
        line_continuity_floor_ratio: float = 0.0,
        line_continuity_floor_quantile: float = 0.75,
        line_continuity_floor_source: str = "pred",
    ) -> None:
        self.background_model = background_model
        self.peak_model = peak_model
        self.background_anchor_model = background_anchor_model
        self.peak_anchor_model = peak_anchor_model
        self.line_gate_model = line_gate_model
        self.background_nfe = background_nfe
        self.peak_nfe = peak_nfe
        self.gate_mode = gate_mode
        self.gate_source = gate_source
        self.freq_quantile = freq_quantile
        self.pixel_quantile = pixel_quantile
        self.freq_radius = freq_radius
        self.blend_alpha = blend_alpha
        self.line_gate_threshold = line_gate_threshold
        self.line_gate_temperature = line_gate_temperature
        self.line_continuity_floor_ratio = line_continuity_floor_ratio
        self.line_continuity_floor_quantile = line_continuity_floor_quantile
        self.line_continuity_floor_source = line_continuity_floor_source

    def predict_components(
        self,
        interf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        background_anchor = make_anchor(self.background_anchor_model, interf)
        peak_anchor = make_anchor(self.peak_anchor_model, interf)
        background = flow_sample(self.background_model, background_anchor, self.background_nfe)
        peak = flow_sample(self.peak_model, peak_anchor, self.peak_nfe)
        if self.line_gate_model is not None:
            logits = self.line_gate_model(line_gate_detector_features(interf, background, peak))
            gate = detector_logits_to_gate(
                logits,
                width=interf.shape[-1],
                threshold=self.line_gate_threshold,
                temperature=self.line_gate_temperature,
            )
        else:
            source = select_gate_source(self.gate_source, interf, background, peak)
            gate = make_peak_gate(
                source,
                mode=self.gate_mode,
                freq_quantile=self.freq_quantile,
                pixel_quantile=self.pixel_quantile,
                freq_radius=self.freq_radius,
            )
        pred = blend_predictions(background, peak, gate, self.blend_alpha)
        if self.line_continuity_floor_ratio > 0.0:
            reference = peak if self.line_continuity_floor_source == "peak" else pred
            pred = apply_line_continuity_floor(
                pred,
                reference,
                gate,
                floor_ratio=self.line_continuity_floor_ratio,
                quantile=self.line_continuity_floor_quantile,
            )
        return pred.detach(), background.detach(), peak.detach(), gate.detach()

    def predict(self, interf: torch.Tensor) -> torch.Tensor:
        pred, _, _, _ = self.predict_components(interf)
        return pred


def build_teacher(args: argparse.Namespace, device: torch.device) -> FlowHybridTeacher:
    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
    line_gate_model = load_line_gate_model(args.line_gate_checkpoint, device, args.line_gate_base_channels)
    return FlowHybridTeacher(
        background_model=background_model,
        peak_model=peak_model,
        background_anchor_model=background_anchor_model,
        peak_anchor_model=peak_anchor_model,
        background_nfe=args.background_nfe,
        peak_nfe=args.peak_nfe,
        gate_mode=args.gate_mode,
        gate_source=args.gate_source,
        freq_quantile=args.freq_quantile,
        pixel_quantile=args.pixel_quantile,
        freq_radius=args.freq_radius,
        blend_alpha=args.blend_alpha,
        line_gate_model=line_gate_model,
        line_gate_threshold=args.line_gate_threshold,
        line_gate_temperature=args.line_gate_temperature,
        line_continuity_floor_ratio=args.line_continuity_floor_ratio,
        line_continuity_floor_quantile=args.line_continuity_floor_quantile,
        line_continuity_floor_source=args.line_continuity_floor_source,
    )


def evaluate(
    student: PeakGatedSpectrogramUNet,
    teacher: FlowHybridTeacher,
    loader: DataLoader,
    device: torch.device,
    loss_weights: StudentLossWeights,
) -> dict[str, float]:
    student.eval()
    records = []
    with torch.no_grad():
        for raw, interf in loader:
            raw = raw.to(device, non_blocking=True).float()
            interf = interf.to(device, non_blocking=True).float()
            teacher_pred = teacher.predict(interf)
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
    student: PeakGatedSpectrogramUNet,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    student.eval()
    sample = sample[:1].to(device).float()
    with torch.no_grad():
        for _ in range(warmup):
            _ = student(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(iters):
            start = time.perf_counter()
            _ = student(sample)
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
        indices=load_indices(args.train_indices, "train_indices") if args.train_indices else None,
    )
    eval_dataset = maybe_subset(
        CachedStftDataset(args.eval_cache),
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
    student = PeakGatedSpectrogramUNet(base_channels=args.base_channels).to(device)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        student.load_state_dict(checkpoint["model"])
    teacher = build_teacher(args, device)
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
                    teacher_pred = teacher.predict(interf)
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
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                train_records.append(metrics)
                if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                    break
            eval_metrics = evaluate(student, teacher, eval_loader, device, loss_weights)
            latency = measure_latency(student, next(iter(eval_loader))[1], device, args.latency_warmup, args.latency_iters)
            record = {
                "epoch": epoch,
                "train": aggregate(train_records),
                "eval": eval_metrics,
                "latency": latency,
                "teacher": {
                    "background_checkpoint": args.background_checkpoint,
                    "background_anchor_checkpoint": args.background_anchor_checkpoint,
                    "peak_checkpoint": args.peak_checkpoint,
                    "peak_anchor_checkpoint": args.peak_anchor_checkpoint,
                    "background_nfe": args.background_nfe,
                    "peak_nfe": args.peak_nfe,
                    "gate_mode": args.gate_mode,
                    "gate_source": args.gate_source,
                    "freq_quantile": args.freq_quantile,
                    "pixel_quantile": args.pixel_quantile,
                    "freq_radius": args.freq_radius,
                    "blend_alpha": args.blend_alpha,
                    "line_gate_checkpoint": args.line_gate_checkpoint,
                    "line_gate_base_channels": args.line_gate_base_channels,
                    "line_gate_threshold": args.line_gate_threshold,
                    "line_gate_temperature": args.line_gate_temperature,
                    "line_continuity_floor_ratio": args.line_continuity_floor_ratio,
                    "line_continuity_floor_quantile": args.line_continuity_floor_quantile,
                    "line_continuity_floor_source": args.line_continuity_floor_source,
                },
                "init_checkpoint": args.init_checkpoint,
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
