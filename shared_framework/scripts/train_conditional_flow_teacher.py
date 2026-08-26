#!/usr/bin/env python3
"""Train a residual-anchored conditional Rectified Flow teacher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
    ResidualSpectrogramUNet,
    conditional_velocity_has_line_aux_state,
    conditional_velocity_positive_channels_from_state_dict,
    restoration_loss,
    line_false_positive_loss,
    line_gate_detector_loss,
    line_mask_frequency_target,
    spectral_training_weight,
    weighted_l1,
)
from scripts.make_dataset_split import load_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--anchor-checkpoint", default=None)
    parser.add_argument("--anchor-base-channels", type=int, default=None)
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--eval-start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--train-indices", default=None)
    parser.add_argument("--eval-indices", default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--eval-nfe", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--best-nfe", type=int, default=1)
    parser.add_argument("--best-metric", default="pred_mse")
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=30)
    parser.add_argument("--loss-raw-focus", type=float, default=6.0)
    parser.add_argument("--loss-residual-focus", type=float, default=2.0)
    parser.add_argument("--loss-peak-focus", type=float, default=12.0)
    parser.add_argument("--loss-peak-quantile", type=float, default=0.985)
    parser.add_argument("--loss-peak-mag-l1", type=float, default=1.0)
    parser.add_argument("--loss-line-focus", type=float, default=0.0)
    parser.add_argument("--loss-line-freq-quantile", type=float, default=0.985)
    parser.add_argument("--loss-line-false-positive", type=float, default=0.0)
    parser.add_argument("--loss-endpoint-weight", type=float, default=0.5)
    parser.add_argument("--loss-one-step-weight", type=float, default=0.0)
    parser.add_argument("--positive-condition", action="store_true")
    parser.add_argument("--positive-condition-dropout", type=float, default=0.15)
    parser.add_argument("--positive-condition-channels", type=int, default=1)
    parser.add_argument("--positive-condition-eval-source", choices=("none", "raw", "self-aux"), default="self-aux")
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--self-positive-topk", type=int, default=0)
    parser.add_argument("--line-aux", action="store_true")
    parser.add_argument("--loss-line-aux-weight", type=float, default=0.0)
    parser.add_argument("--trainable-scope", choices=("all", "positive-aux"), default="all")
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


def load_anchor_model(path: str | None, base_channels: int | None, device: torch.device):
    if path is None:
        return None
    checkpoint = torch.load(path, map_location=device)
    channels = base_channels or int(checkpoint.get("args", {}).get("base_channels", 32))
    model = ResidualSpectrogramUNet(base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def checkpoint_positive_condition_channels(checkpoint: dict) -> int:
    args = checkpoint.get("args", {})
    if bool(args.get("positive_condition", False)):
        return int(args.get("positive_condition_channels", 1))
    return conditional_velocity_positive_channels_from_state_dict(checkpoint["model"])


def checkpoint_has_line_aux(checkpoint: dict) -> bool:
    args = checkpoint.get("args", {})
    return bool(args.get("line_aux", False)) or conditional_velocity_has_line_aux_state(checkpoint["model"])


def load_conditional_velocity_state_dict(
    model: ConditionalVelocityUNet,
    state_dict: dict[str, torch.Tensor],
) -> None:
    current = model.state_dict()
    patched = {}
    for key, value in state_dict.items():
        if key not in current:
            continue
        if current[key].shape == value.shape:
            patched[key] = value
            continue
        if (
            key == "net.stem.weight"
            and value.ndim == 4
            and current[key].ndim == 4
            and current[key].shape[0] == value.shape[0]
            and current[key].shape[2:] == value.shape[2:]
            and current[key].shape[1] >= value.shape[1]
        ):
            stem = current[key].clone()
            stem[:, : value.shape[1]] = value
            stem[:, value.shape[1] :] = 0.0
            patched[key] = stem
    current.update(patched)
    model.load_state_dict(current)


def load_init_checkpoint(
    model: ConditionalVelocityUNet,
    path: str | None,
    device: torch.device,
) -> int:
    if path is None:
        return 0
    checkpoint = torch.load(path, map_location=device)
    load_conditional_velocity_state_dict(model, checkpoint["model"])
    return int(checkpoint.get("epoch", 0))


def configure_trainable_scope(model: ConditionalVelocityUNet, scope: str) -> None:
    if scope == "all":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return
    if scope != "positive-aux":
        raise ValueError(f"unknown trainable scope: {scope}")
    if model.positive_condition_channels <= 0:
        raise ValueError("positive-aux scope requires positive condition channels")
    if model.line_aux_head is None:
        raise ValueError("positive-aux scope requires line_aux=True")

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    stem_weight = model.net.stem.weight
    stem_weight.requires_grad_(True)
    mask = torch.zeros_like(stem_weight)
    mask[:, 5:, :, :] = 1.0
    stem_weight.register_hook(lambda grad: grad * mask)

    for parameter in model.line_aux_head.parameters():
        parameter.requires_grad_(True)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def make_anchor(anchor_model, interf: torch.Tensor) -> torch.Tensor:
    if anchor_model is None:
        return interf
    with torch.no_grad():
        return anchor_model(interf).detach()


def make_positive_line_condition(
    raw: torch.Tensor,
    *,
    freq_quantile: float,
    dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    condition = line_mask_frequency_target(raw, freq_quantile)
    if training and dropout > 0.0:
        keep = (torch.rand(condition.shape[0], 1, 1, 1, device=condition.device) >= dropout).to(condition.dtype)
        condition = condition * keep
    return condition


def guided_velocity(
    model: ConditionalVelocityUNet,
    x_t: torch.Tensor,
    anchor: torch.Tensor,
    t: torch.Tensor,
    *,
    positive_condition: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    self_positive_condition: bool = False,
    self_positive_topk: int = 0,
) -> torch.Tensor:
    positive_condition_channels = int(getattr(model, "positive_condition_channels", 0))
    if positive_condition_channels == 0:
        return model(x_t, anchor, t)
    if positive_condition is None and self_positive_condition:
        null_output = model(x_t, anchor, t, return_aux=True)
        if not isinstance(null_output, tuple):
            return model(x_t, anchor, t)
        null_velocity, aux = null_output
        if "line_logits" not in aux:
            return null_velocity
        positive_condition = torch.sigmoid(aux["line_logits"]).detach()
        if self_positive_topk > 0:
            score = positive_condition[:, 0, :, 0]
            topk = min(self_positive_topk, score.shape[1])
            indices = torch.topk(score, k=topk, dim=1).indices
            hard_condition = torch.zeros_like(score)
            hard_condition.scatter_(1, indices, 1.0)
            positive_condition = hard_condition[:, None, :, None]
        if cfg_scale == 0.0:
            return null_velocity
        positive_velocity = model(x_t, anchor, t, positive_condition=positive_condition)
        return null_velocity + cfg_scale * (positive_velocity - null_velocity)
    if positive_condition is None:
        return model(x_t, anchor, t)
    if cfg_scale == 1.0:
        return model(x_t, anchor, t, positive_condition=positive_condition)
    positive_velocity = model(x_t, anchor, t, positive_condition=positive_condition)
    null_velocity = model(x_t, anchor, t, positive_condition=torch.zeros_like(positive_condition))
    return null_velocity + cfg_scale * (positive_velocity - null_velocity)


def flow_sample(
    model: ConditionalVelocityUNet,
    anchor: torch.Tensor,
    nfe: int,
    *,
    positive_condition: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    self_positive_condition: bool = False,
    self_positive_topk: int = 0,
) -> torch.Tensor:
    x = anchor
    batch_size = anchor.shape[0]
    for index in range(nfe):
        t = torch.full((batch_size,), (index + 0.5) / nfe, device=anchor.device)
        velocity = guided_velocity(
            model,
            x,
            anchor,
            t,
            positive_condition=positive_condition,
            cfg_scale=cfg_scale,
            self_positive_condition=self_positive_condition,
            self_positive_topk=self_positive_topk,
        )
        x = x + velocity / nfe
    return x


def flow_loss(
    model: ConditionalVelocityUNet,
    raw: torch.Tensor,
    anchor: torch.Tensor,
    loss_weights: LossWeights,
    *,
    endpoint_weight: float = 0.5,
    one_step_weight: float = 0.0,
    positive_condition_dropout: float = 0.0,
    line_aux_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch_size = raw.shape[0]
    t = torch.rand(batch_size, device=raw.device)
    t_expand = t.view(-1, 1, 1, 1)
    x_t = (1.0 - t_expand) * anchor + t_expand * raw
    target_velocity = raw - anchor
    positive_condition = None
    if model.positive_condition_channels > 0:
        positive_condition = make_positive_line_condition(
            raw,
            freq_quantile=loss_weights.line_freq_quantile,
            dropout=positive_condition_dropout,
            training=True,
        )
    model_output = model(
        x_t,
        anchor,
        t,
        positive_condition=positive_condition,
        return_aux=line_aux_weight > 0.0,
    )
    if line_aux_weight > 0.0:
        pred_velocity, aux = model_output
    else:
        pred_velocity = model_output
        aux = {}
    weight = spectral_training_weight(raw, anchor, loss_weights)
    velocity_l1 = weighted_l1(pred_velocity, target_velocity, weight)
    endpoint = x_t + (1.0 - t_expand) * pred_velocity
    endpoint_l1 = weighted_l1(endpoint, raw, weight)
    line_fp = line_false_positive_loss(endpoint, raw, loss_weights.line_freq_quantile)
    loss = velocity_l1 + endpoint_weight * endpoint_l1 + loss_weights.line_false_positive * line_fp
    metrics = {
        "loss": float(loss.detach().cpu()),
        "velocity_l1": float(velocity_l1.detach().cpu()),
        "endpoint_l1": float(endpoint_l1.detach().cpu()),
        "line_false_positive_loss": float(line_fp.detach().cpu()),
        "velocity_mse": float(F.mse_loss(pred_velocity, target_velocity).detach().cpu()),
    }
    if line_aux_weight > 0.0:
        if "line_logits" not in aux:
            raise ValueError("line_aux_weight requires ConditionalVelocityUNet(line_aux=True)")
        line_target = line_mask_frequency_target(raw, loss_weights.line_freq_quantile)
        line_aux_loss, line_aux_metrics = line_gate_detector_loss(
            aux["line_logits"],
            line_target,
            count_weight=0.0,
        )
        loss = loss + line_aux_weight * line_aux_loss
        metrics["loss"] = float(loss.detach().cpu())
        metrics["line_aux_loss"] = float(line_aux_loss.detach().cpu())
        metrics["line_aux_focal"] = line_aux_metrics["loss_focal"]
        metrics["line_aux_tversky"] = line_aux_metrics["loss_tversky"]
    if one_step_weight > 0.0:
        mid_t = torch.full((batch_size,), 0.5, device=raw.device)
        one_step_pred = anchor + model(anchor, anchor, mid_t, positive_condition=positive_condition)
        one_step_loss, one_step_metrics = restoration_loss(
            one_step_pred,
            raw,
            anchor,
            loss_weights,
        )
        loss = loss + one_step_weight * one_step_loss
        metrics["loss"] = float(loss.detach().cpu())
        metrics["one_step_loss"] = float(one_step_loss.detach().cpu())
        metrics["one_step_pred_mse"] = one_step_metrics["pred_mse"]
    return loss, metrics


def average(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    return {key: sum(item[key] for item in records) / len(records) for key in records[0]}


def best_eval_value(eval_metrics: dict[str, dict[str, float]], best_nfe: int, best_metric: str) -> float:
    key = f"nfe_{best_nfe}"
    if key not in eval_metrics:
        raise KeyError(f"missing eval metrics for {key}")
    metrics = eval_metrics[key]
    if best_metric not in metrics:
        raise KeyError(f"missing best metric {best_metric!r} in {key}")
    return metrics[best_metric]


def evaluate(
    model: ConditionalVelocityUNet,
    anchor_model,
    loader: DataLoader,
    device: torch.device,
    nfe_values: list[int],
    *,
    positive_condition_source: str = "none",
    positive_condition_freq_quantile: float = 0.985,
    cfg_scale: float = 1.0,
    self_positive_topk: int = 0,
) -> dict[str, dict[str, float]]:
    model.eval()
    output: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for nfe in nfe_values:
            records = []
            for raw, interf in loader:
                raw = raw.to(device).float()
                interf = interf.to(device).float()
                anchor = make_anchor(anchor_model, interf)
                positive_condition = None
                if model.positive_condition_channels > 0 and positive_condition_source == "raw":
                    positive_condition = make_positive_line_condition(
                        raw,
                        freq_quantile=positive_condition_freq_quantile,
                    )
                pred = flow_sample(
                    model,
                    anchor,
                    nfe,
                    positive_condition=positive_condition,
                    cfg_scale=cfg_scale,
                    self_positive_condition=positive_condition_source == "self-aux",
                    self_positive_topk=self_positive_topk,
                )
                _, metrics = restoration_loss(pred, raw, interf)
                metrics["anchor_mse"] = float(F.mse_loss(anchor, raw).detach().cpu())
                records.append(metrics)
            output[f"nfe_{nfe}"] = average(records)
    return output


def measure_latency(
    model: ConditionalVelocityUNet,
    anchor_model,
    sample: torch.Tensor,
    device: torch.device,
    nfe_values: list[int],
    warmup: int,
    iters: int,
    *,
    cfg_scale: float = 1.0,
    self_positive_condition: bool = False,
    self_positive_topk: int = 0,
) -> dict[str, dict[str, float]]:
    sample = sample[:1].to(device).float()
    anchor = make_anchor(anchor_model, sample)
    results = {}
    with torch.no_grad():
        for nfe in nfe_values:
            for _ in range(warmup):
                _ = flow_sample(
                    model,
                    anchor,
                    nfe,
                    cfg_scale=cfg_scale,
                    self_positive_condition=self_positive_condition,
                    self_positive_topk=self_positive_topk,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings = []
            for _ in range(iters):
                start = time.perf_counter()
                _ = flow_sample(
                    model,
                    anchor,
                    nfe,
                    cfg_scale=cfg_scale,
                    self_positive_condition=self_positive_condition,
                    self_positive_topk=self_positive_topk,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timings.append((time.perf_counter() - start) * 1000.0)
            values = torch.tensor(timings)
            results[f"nfe_{nfe}"] = {
                "latency_ms_mean": float(values.mean()),
                "latency_ms_p50": float(values.quantile(0.50)),
                "latency_ms_p95": float(values.quantile(0.95)),
            }
    return results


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
    positive_condition_channels = args.positive_condition_channels if args.positive_condition else 0
    model = ConditionalVelocityUNet(
        base_channels=args.base_channels,
        positive_condition_channels=positive_condition_channels,
        line_aux=args.line_aux or args.loss_line_aux_weight > 0.0,
    ).to(device)
    start_epoch = load_init_checkpoint(model, args.init_checkpoint, device)
    configure_trainable_scope(model, args.trainable_scope)
    anchor_model = load_anchor_model(args.anchor_checkpoint, args.anchor_base_channels, device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr)
    loss_weights = LossWeights(
        raw_focus=args.loss_raw_focus,
        residual_focus=args.loss_residual_focus,
        interference_suppression=0.0,
        peak_focus=args.loss_peak_focus,
        peak_quantile=args.loss_peak_quantile,
        peak_mag_l1=args.loss_peak_mag_l1,
        line_focus=args.loss_line_focus,
        line_freq_quantile=args.loss_line_freq_quantile,
        line_false_positive=args.loss_line_false_positive,
    )
    best_eval = float("inf")

    with (work_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_records = []
            for step, (raw, interf) in enumerate(train_loader, start=1):
                raw = raw.to(device, non_blocking=True).float()
                interf = interf.to(device, non_blocking=True).float()
                anchor = make_anchor(anchor_model, interf)
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = flow_loss(
                    model,
                    raw,
                    anchor,
                    loss_weights,
                    endpoint_weight=args.loss_endpoint_weight,
                    one_step_weight=args.loss_one_step_weight,
                    positive_condition_dropout=args.positive_condition_dropout,
                    line_aux_weight=args.loss_line_aux_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_records.append(metrics)
                if args.steps_per_epoch is not None and step >= args.steps_per_epoch:
                    break
            eval_metrics = evaluate(
                model,
                anchor_model,
                eval_loader,
                device,
                args.eval_nfe,
                positive_condition_source=args.positive_condition_eval_source,
                positive_condition_freq_quantile=args.loss_line_freq_quantile,
                cfg_scale=args.cfg_scale,
                self_positive_topk=args.self_positive_topk,
            )
            latency = measure_latency(
                model,
                anchor_model,
                next(iter(eval_loader))[1],
                device,
                args.eval_nfe,
                args.latency_warmup,
                args.latency_iters,
                cfg_scale=args.cfg_scale,
                self_positive_condition=args.positive_condition_eval_source == "self-aux",
                self_positive_topk=args.self_positive_topk,
            )
            record = {
                "epoch": start_epoch + epoch,
                "train": average(train_records),
                "eval": eval_metrics,
                "latency": latency,
                "anchor_checkpoint": args.anchor_checkpoint,
                "init_checkpoint": args.init_checkpoint,
                "trainable_scope": args.trainable_scope,
                "trainable_parameters": count_trainable_parameters(model),
            }
            print(json.dumps(record, indent=2, ensure_ascii=False))
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            checkpoint_payload = {
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": start_epoch + epoch,
                "eval": eval_metrics,
            }
            torch.save(checkpoint_payload, work_dir / "last.pt")
            current_eval = best_eval_value(eval_metrics, args.best_nfe, args.best_metric)
            if current_eval < best_eval:
                best_eval = current_eval
                checkpoint_payload["best_nfe"] = args.best_nfe
                checkpoint_payload["best_metric"] = args.best_metric
                checkpoint_payload["best_value"] = best_eval
                torch.save(checkpoint_payload, work_dir / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
