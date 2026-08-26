#!/usr/bin/env python3
"""Evaluate a deployable two-Flow peak/background blend for STFT restoration."""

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
    apply_line_frequency_prior,
    ConditionalVelocityUNet,
    apply_line_continuity_floor,
    attenuate_outside_frequency_prior,
    boost_line_gate_with_prior_nms,
    conditional_velocity_has_line_aux_state,
    conditional_velocity_positive_channels_from_state_dict,
    detector_logits_to_gate,
    line_gate_detector_features,
    make_line_gate_detector,
)
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics, save_visualization
from scripts.make_dataset_split import load_indices
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--background-checkpoint", required=True)
    parser.add_argument("--background-anchor-checkpoint", default=None)
    parser.add_argument("--peak-checkpoint", required=True)
    parser.add_argument("--peak-anchor-checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--background-nfe", type=int, default=4)
    parser.add_argument("--peak-nfe", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--indices", default=None)
    parser.add_argument("--save-first", type=int, default=16)
    parser.add_argument(
        "--gate-mode",
        choices=("line", "pixel", "hybrid", "banded-line"),
        default="banded-line",
        help="Frequency-line, pixel, union, or two-level frequency-line gate.",
    )
    parser.add_argument(
        "--gate-source",
        choices=("interf", "background", "peak", "difference"),
        default="difference",
        help="Deployable tensor used to infer the peak gate.",
    )
    parser.add_argument("--freq-quantile", type=float, default=0.985)
    parser.add_argument("--outer-freq-quantile", type=float, default=0.980)
    parser.add_argument("--pixel-quantile", type=float, default=0.995)
    parser.add_argument("--freq-radius", type=int, default=0)
    parser.add_argument("--blend-alpha", type=float, default=1.25)
    parser.add_argument("--outer-blend-alpha", type=float, default=1.2)
    parser.add_argument("--blend-mode", choices=("linear", "projected"), default="linear")
    parser.add_argument("--project-reference", choices=("peak", "background"), default="peak")
    parser.add_argument("--project-parallel-scale", type=float, default=1.0)
    parser.add_argument("--project-orthogonal-scale", type=float, default=1.25)
    parser.add_argument("--line-gate-checkpoint", default=None)
    parser.add_argument("--line-gate-base-channels", type=int, default=None)
    parser.add_argument("--line-gate-threshold", type=float, default=None)
    parser.add_argument("--line-gate-temperature", type=float, default=1.0)
    parser.add_argument("--line-gate-hysteresis-high", type=float, default=None)
    parser.add_argument("--line-gate-hysteresis-low", type=float, default=None)
    parser.add_argument("--line-gate-hysteresis-radius", type=int, default=2)
    parser.add_argument("--line-prior-min-bin", type=int, default=None)
    parser.add_argument("--line-prior-max-bin", type=int, default=None)
    parser.add_argument("--line-prior-nms-topk", type=int, default=0)
    parser.add_argument("--line-prior-nms-radius", type=int, default=0)
    parser.add_argument("--line-prior-nms-boost", type=float, default=0.0)
    parser.add_argument("--line-prior-outside-scale", type=float, default=1.0)
    parser.add_argument("--line-continuity-floor-ratio", type=float, default=0.0)
    parser.add_argument("--line-continuity-floor-quantile", type=float, default=0.75)
    parser.add_argument("--line-continuity-floor-source", choices=("pred", "peak"), default="pred")
    parser.add_argument("--line-continuity-floor-mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--line-continuity-floor-min-ratio", type=float, default=0.2)
    parser.add_argument("--line-continuity-floor-max-ratio", type=float, default=0.65)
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


def load_line_gate_model(
    path: str | Path | None,
    device: torch.device,
    base_channels: int | None = None,
) -> torch.nn.Module | None:
    if path is None:
        return None
    checkpoint = torch.load(path, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    channels = base_channels or int(checkpoint_args.get("base_channels", 16))
    detector_type = checkpoint_args.get("detector_type", "conv2d")
    model = make_line_gate_detector(detector_type, base_channels=channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def complex_magnitude(stft: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(stft[:, 0].square() + stft[:, 1].square() + 1e-8)


def expand_frequency_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    expanded = mask.clone()
    for offset in range(1, radius + 1):
        expanded[:, offset:] |= mask[:, :-offset]
        expanded[:, :-offset] |= mask[:, offset:]
    return expanded


def line_gate(source: torch.Tensor, quantile: float, radius: int) -> torch.Tensor:
    mag = complex_magnitude(source)
    line_score = mag.mean(dim=-1)
    threshold = torch.quantile(line_score, quantile, dim=1)
    gate_freq = line_score >= threshold[:, None]
    gate_freq = expand_frequency_mask(gate_freq, radius)
    return gate_freq[:, None, :, None].to(source.dtype).expand(-1, 2, -1, source.shape[-1])


def pixel_gate(source: torch.Tensor, quantile: float) -> torch.Tensor:
    mag = complex_magnitude(source)
    threshold = torch.quantile(mag.flatten(start_dim=1), quantile, dim=1)
    gate = mag >= threshold[:, None, None]
    return gate[:, None, :, :].to(source.dtype).expand(-1, 2, -1, -1)


def banded_line_gate(
    source: torch.Tensor,
    *,
    inner_quantile: float,
    outer_quantile: float,
    radius: int,
    outer_alpha_ratio: float,
) -> torch.Tensor:
    outer_gate = line_gate(source, outer_quantile, radius) * outer_alpha_ratio
    inner_gate = line_gate(source, inner_quantile, radius)
    return torch.maximum(outer_gate, inner_gate)


def select_gate_source(
    gate_source: str,
    interf: torch.Tensor,
    background: torch.Tensor,
    peak: torch.Tensor,
) -> torch.Tensor:
    if gate_source == "interf":
        return interf
    if gate_source == "background":
        return background
    if gate_source == "peak":
        return peak
    if gate_source == "difference":
        return peak - background
    raise ValueError(f"unknown gate source: {gate_source}")


def make_peak_gate(
    source: torch.Tensor,
    *,
    mode: str,
    freq_quantile: float,
    outer_freq_quantile: float | None = None,
    pixel_quantile: float,
    freq_radius: int,
    outer_alpha_ratio: float = 1.0,
) -> torch.Tensor:
    if mode == "line":
        return line_gate(source, freq_quantile, freq_radius)
    if mode == "pixel":
        return pixel_gate(source, pixel_quantile)
    if mode == "hybrid":
        return torch.maximum(
            line_gate(source, freq_quantile, freq_radius),
            pixel_gate(source, pixel_quantile),
        )
    if mode == "banded-line":
        return banded_line_gate(
            source,
            inner_quantile=freq_quantile,
            outer_quantile=outer_freq_quantile if outer_freq_quantile is not None else freq_quantile,
            radius=freq_radius,
            outer_alpha_ratio=outer_alpha_ratio,
        )
    raise ValueError(f"unknown gate mode: {mode}")


def blend_predictions(
    background: torch.Tensor,
    peak: torch.Tensor,
    gate: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    gate = gate * alpha
    return background * (1.0 - gate) + peak * gate


def projected_blend_predictions(
    background: torch.Tensor,
    peak: torch.Tensor,
    gate: torch.Tensor,
    *,
    reference: str = "peak",
    parallel_scale: float = 1.0,
    orthogonal_scale: float = 1.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    update = peak - background
    if reference == "peak":
        basis = peak
    elif reference == "background":
        basis = background
    else:
        raise ValueError(f"unknown projection reference: {reference}")
    dims = (1, 2, 3)
    coefficient = torch.sum(update * basis, dim=dims, keepdim=True) / torch.sum(
        basis.square(),
        dim=dims,
        keepdim=True,
    ).clamp_min(eps)
    parallel = coefficient * basis
    orthogonal = update - parallel
    guided_update = parallel_scale * parallel + orthogonal_scale * orthogonal
    return background + gate * guided_update


def hysteresis_detector_gate(
    logits: torch.Tensor,
    width: int,
    *,
    temperature: float = 1.0,
    high: float = 0.7,
    low: float = 0.3,
    radius: int = 2,
) -> torch.Tensor:
    probs = torch.sigmoid(logits / temperature)
    high_mask = probs[:, 0, :, 0] >= high
    low_mask = probs[:, 0, :, 0] >= low
    seed_region = expand_frequency_mask(high_mask, radius)
    active = low_mask & seed_region
    values = probs[:, :, :, :1] * active[:, None, :, None].to(probs.dtype)
    return values.expand(-1, 2, -1, width)


def apply_adaptive_line_continuity_floor(
    pred: torch.Tensor,
    reference: torch.Tensor,
    gate: torch.Tensor,
    *,
    min_ratio: float = 0.2,
    max_ratio: float = 0.65,
    quantile: float = 0.75,
    eps: float = 1e-8,
) -> torch.Tensor:
    if max_ratio <= 0.0:
        return pred
    pred_mag = complex_magnitude(pred).clamp_min(eps)
    ref_mag = complex_magnitude(reference)
    line_level = torch.quantile(ref_mag, quantile, dim=-1, keepdim=True).clamp_min(eps)
    gate_weight = gate[:, :1].mean(dim=1).clamp(0.0, 1.0)
    weakness = torch.relu(line_level - pred_mag) / line_level
    ratio = min_ratio + (max_ratio - min_ratio) * weakness
    floor = ratio.clamp(0.0, max_ratio) * line_level * gate_weight
    scale = torch.maximum(torch.ones_like(pred_mag), floor / pred_mag)
    return pred * scale[:, None, :, :]


def prefixed(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items() if key.startswith("pred_")}


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    params = StftParams()
    dataset = CachedStftDataset(args.cache, return_scale=True)
    if args.indices is not None:
        indices = load_indices(args.indices, "indices")
        dataset = Subset(dataset, indices if args.limit is None else indices[: args.limit])
    elif args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)
    line_gate_model = load_line_gate_model(args.line_gate_checkpoint, device, args.line_gate_base_channels)

    blend_metrics: list[dict[str, float]] = []
    background_metrics: list[dict[str, float]] = []
    peak_metrics: list[dict[str, float]] = []
    gate_metrics: list[dict[str, float]] = []
    sample_index = 0
    with torch.no_grad(), (out_dir / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            background_anchor = make_anchor(background_anchor_model, interf)
            peak_anchor = make_anchor(peak_anchor_model, interf)
            background = flow_sample(background_model, background_anchor, args.background_nfe)
            peak = flow_sample(peak_model, peak_anchor, args.peak_nfe)
            if line_gate_model is None:
                source = select_gate_source(args.gate_source, interf, background, peak)
                gate = make_peak_gate(
                    source,
                    mode=args.gate_mode,
                    freq_quantile=args.freq_quantile,
                    outer_freq_quantile=args.outer_freq_quantile,
                    pixel_quantile=args.pixel_quantile,
                    freq_radius=args.freq_radius,
                    outer_alpha_ratio=args.outer_blend_alpha / args.blend_alpha,
                )
            else:
                logits = line_gate_model(line_gate_detector_features(interf, background, peak))
                if (
                    args.line_gate_hysteresis_high is not None
                    and args.line_gate_hysteresis_low is not None
                ):
                    gate = hysteresis_detector_gate(
                        logits,
                        width=interf.shape[-1],
                        temperature=args.line_gate_temperature,
                        high=args.line_gate_hysteresis_high,
                        low=args.line_gate_hysteresis_low,
                        radius=args.line_gate_hysteresis_radius,
                    )
                else:
                    gate = detector_logits_to_gate(
                        logits,
                        width=interf.shape[-1],
                        threshold=args.line_gate_threshold,
                        temperature=args.line_gate_temperature,
                    )
            gate = apply_line_frequency_prior(
                gate,
                min_bin=args.line_prior_min_bin,
                max_bin=args.line_prior_max_bin,
            )
            gate = boost_line_gate_with_prior_nms(
                gate,
                topk=args.line_prior_nms_topk,
                radius=args.line_prior_nms_radius,
                boost=args.line_prior_nms_boost,
                min_bin=args.line_prior_min_bin,
                max_bin=args.line_prior_max_bin,
            )
            if args.blend_mode == "projected":
                pred = projected_blend_predictions(
                    background,
                    peak,
                    gate,
                    reference=args.project_reference,
                    parallel_scale=args.project_parallel_scale,
                    orthogonal_scale=args.project_orthogonal_scale,
                )
            else:
                pred = blend_predictions(background, peak, gate, args.blend_alpha)
            if args.line_continuity_floor_ratio > 0.0:
                reference = peak if args.line_continuity_floor_source == "peak" else pred
                if args.line_continuity_floor_mode == "adaptive":
                    pred = apply_adaptive_line_continuity_floor(
                        pred,
                        reference,
                        gate,
                        min_ratio=args.line_continuity_floor_min_ratio,
                        max_ratio=args.line_continuity_floor_max_ratio,
                        quantile=args.line_continuity_floor_quantile,
                    )
                else:
                    pred = apply_line_continuity_floor(
                        pred,
                        reference,
                        gate,
                        floor_ratio=args.line_continuity_floor_ratio,
                        quantile=args.line_continuity_floor_quantile,
                    )
            pred = attenuate_outside_frequency_prior(
                pred,
                min_bin=args.line_prior_min_bin,
                max_bin=args.line_prior_max_bin,
                outside_scale=args.line_prior_outside_scale,
            )
            for batch_index in range(raw.shape[0]):
                scalar = float(scale[batch_index])
                raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                background_np = background[batch_index].detach().cpu().numpy() * scalar
                peak_np = peak[batch_index].detach().cpu().numpy() * scalar

                item_metrics = complex_metrics(pred_np, raw_np, interf_np, params)
                item_background = complex_metrics(background_np, raw_np, interf_np, params)
                item_peak = complex_metrics(peak_np, raw_np, interf_np, params)
                gate_fraction = float(gate[batch_index, 0].detach().float().mean().cpu())
                item_gate = {"gate_fraction": gate_fraction}

                item_metrics["sample_index"] = float(sample_index)
                item_metrics.update(prefixed(item_background, "background"))
                item_metrics.update(prefixed(item_peak, "peak"))
                item_metrics.update(item_gate)
                blend_metrics.append({key: value for key, value in item_metrics.items() if not key.startswith(("background_", "peak_"))})
                background_metrics.append(item_background)
                peak_metrics.append(item_peak)
                gate_metrics.append(item_gate)
                handle.write(json.dumps(item_metrics, ensure_ascii=False) + "\n")
                if sample_index < args.save_first:
                    save_visualization(
                        out_dir / "figures" / f"sample_{sample_index:04d}.png",
                        interf=interf_np,
                        pred=pred_np,
                        raw=raw_np,
                        title=f"flow peak blend sample {sample_index}",
                    )
                sample_index += 1

    summary: dict[str, Any] = {
        "cache": args.cache,
        "background_checkpoint": args.background_checkpoint,
        "background_anchor_checkpoint": args.background_anchor_checkpoint,
        "peak_checkpoint": args.peak_checkpoint,
        "peak_anchor_checkpoint": args.peak_anchor_checkpoint,
        "background_nfe": args.background_nfe,
        "peak_nfe": args.peak_nfe,
        "gate_mode": args.gate_mode,
        "gate_source": args.gate_source,
        "freq_quantile": args.freq_quantile,
        "outer_freq_quantile": args.outer_freq_quantile,
        "pixel_quantile": args.pixel_quantile,
        "freq_radius": args.freq_radius,
        "blend_alpha": args.blend_alpha,
        "outer_blend_alpha": args.outer_blend_alpha,
        "blend_mode": args.blend_mode,
        "project_reference": args.project_reference,
        "project_parallel_scale": args.project_parallel_scale,
        "project_orthogonal_scale": args.project_orthogonal_scale,
        "line_gate_checkpoint": args.line_gate_checkpoint,
        "line_gate_threshold": args.line_gate_threshold,
        "line_gate_temperature": args.line_gate_temperature,
        "line_gate_hysteresis_high": args.line_gate_hysteresis_high,
        "line_gate_hysteresis_low": args.line_gate_hysteresis_low,
        "line_gate_hysteresis_radius": args.line_gate_hysteresis_radius,
        "line_prior_min_bin": args.line_prior_min_bin,
        "line_prior_max_bin": args.line_prior_max_bin,
        "line_prior_nms_topk": args.line_prior_nms_topk,
        "line_prior_nms_radius": args.line_prior_nms_radius,
        "line_prior_nms_boost": args.line_prior_nms_boost,
        "line_prior_outside_scale": args.line_prior_outside_scale,
        "line_continuity_floor_ratio": args.line_continuity_floor_ratio,
        "line_continuity_floor_quantile": args.line_continuity_floor_quantile,
        "line_continuity_floor_source": args.line_continuity_floor_source,
        "line_continuity_floor_mode": args.line_continuity_floor_mode,
        "line_continuity_floor_min_ratio": args.line_continuity_floor_min_ratio,
        "line_continuity_floor_max_ratio": args.line_continuity_floor_max_ratio,
        "count": len(blend_metrics),
        "stft_params": asdict(params),
        "metrics": aggregate(blend_metrics),
        "background_metrics": aggregate(background_metrics),
        "peak_metrics": aggregate(peak_metrics),
        "gate_metrics": aggregate(gate_metrics),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
