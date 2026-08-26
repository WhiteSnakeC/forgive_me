#!/usr/bin/env python3
"""Sweep peak/background Flow blend settings with shared model forwards."""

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
from scripts.eval_flow_peak_blend import (
    blend_predictions,
    load_flow_model,
    make_peak_gate,
    select_gate_source,
)
from scripts.eval_residual_baseline import StftParams, aggregate, complex_metrics
from scripts.eval_residual_baseline import line_peak_metrics, line_target_metrics, stack_to_complex
from scripts.train_conditional_flow_teacher import flow_sample, load_anchor_model, make_anchor


def parse_float_list(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def parse_str_list(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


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
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gate-sources", default="peak,difference,interf")
    parser.add_argument("--gate-modes", default="line")
    parser.add_argument("--freq-quantiles", default="0.97,0.975,0.98,0.985")
    parser.add_argument("--outer-freq-quantile", type=float, default=0.980)
    parser.add_argument("--pixel-quantile", type=float, default=0.995)
    parser.add_argument("--freq-radii", default="0,1")
    parser.add_argument("--blend-alphas", default="0.8,1.0,1.2")
    parser.add_argument("--outer-blend-alpha", type=float, default=1.2)
    parser.add_argument("--full-metrics", action="store_true")
    return parser.parse_args()


def config_key(config: dict[str, Any]) -> str:
    key = (
        f"{config['gate_source']}_{config['gate_mode']}"
        f"_q{config['freq_quantile']:.3f}_r{config['freq_radius']}"
        f"_a{config['blend_alpha']:.2f}"
    )
    if config["gate_mode"] == "banded-line":
        key += f"_outerq{config['outer_freq_quantile']:.3f}_outera{config['outer_blend_alpha']:.2f}"
    return key


def make_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for gate_source in parse_str_list(args.gate_sources):
        for gate_mode in parse_str_list(args.gate_modes):
            for freq_quantile in parse_float_list(args.freq_quantiles):
                for freq_radius in parse_int_list(args.freq_radii):
                    for blend_alpha in parse_float_list(args.blend_alphas):
                        configs.append(
                            {
                                "gate_source": gate_source,
                                "gate_mode": gate_mode,
                                "freq_quantile": freq_quantile,
                                "outer_freq_quantile": args.outer_freq_quantile,
                                "pixel_quantile": args.pixel_quantile,
                                "freq_radius": freq_radius,
                                "blend_alpha": blend_alpha,
                                "outer_blend_alpha": args.outer_blend_alpha,
                            }
                        )
    return configs


def score_summary(metrics: dict[str, float]) -> float:
    # Higher is better. Keep count/position/continuity central, with light
    # penalties for worse global restoration.
    return float(
        metrics["pred_line_target_bin_f1"]
        + 0.35 * metrics["pred_line_target_recall"]
        + 0.20 * metrics["pred_line_target_precision"]
        + 0.20 * metrics["pred_line_target_continuity"]
        - 0.05 * metrics["pred_line_target_count_abs_error"]
        - 0.25 * metrics["pred_complex_mse"]
        - 0.05 * metrics.get("pred_time_nrmse", 0.0)
    )


def fast_metrics(pred: torch.Tensor, raw: torch.Tensor, interf: torch.Tensor) -> dict[str, float]:
    pred_c = stack_to_complex(pred)
    raw_c = stack_to_complex(raw)
    interf_c = stack_to_complex(interf)
    metrics = {
        "pred_complex_mse": float((abs(pred_c - raw_c) ** 2).mean()),
        "input_complex_mse": float((abs(interf_c - raw_c) ** 2).mean()),
        "pred_mag_mse": float(((abs(pred_c) - abs(raw_c)) ** 2).mean()),
        "input_mag_mse": float(((abs(interf_c) - abs(raw_c)) ** 2).mean()),
    }
    metrics.update(line_peak_metrics(pred_c, raw_c))
    metrics.update(line_target_metrics(pred_c, raw_c))
    return metrics


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = StftParams()
    device = torch.device(args.device)
    dataset = CachedStftDataset(args.cache, return_scale=True)
    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    configs = make_configs(args)
    records_by_key: dict[str, list[dict[str, float]]] = {config_key(config): [] for config in configs}
    background_model = load_flow_model(Path(args.background_checkpoint), device)
    peak_model = load_flow_model(Path(args.peak_checkpoint), device)
    background_anchor_model = load_anchor_model(args.background_anchor_checkpoint, None, device)
    peak_anchor_model = load_anchor_model(args.peak_anchor_checkpoint, None, device)

    with torch.no_grad():
        for raw, interf, scale in loader:
            raw = raw.to(device).float()
            interf = interf.to(device).float()
            background_anchor = make_anchor(background_anchor_model, interf)
            peak_anchor = make_anchor(peak_anchor_model, interf)
            background = flow_sample(background_model, background_anchor, args.background_nfe)
            peak = flow_sample(peak_model, peak_anchor, args.peak_nfe)

            for config in configs:
                source = select_gate_source(config["gate_source"], interf, background, peak)
                gate = make_peak_gate(
                    source,
                    mode=config["gate_mode"],
                    freq_quantile=config["freq_quantile"],
                    outer_freq_quantile=config["outer_freq_quantile"],
                    pixel_quantile=config["pixel_quantile"],
                    freq_radius=config["freq_radius"],
                    outer_alpha_ratio=config["outer_blend_alpha"] / config["blend_alpha"],
                )
                pred = blend_predictions(background, peak, gate, config["blend_alpha"])
                key = config_key(config)
                for batch_index in range(raw.shape[0]):
                    scalar = float(scale[batch_index])
                    raw_np = raw[batch_index].detach().cpu().numpy() * scalar
                    interf_np = interf[batch_index].detach().cpu().numpy() * scalar
                    pred_np = pred[batch_index].detach().cpu().numpy() * scalar
                    if args.full_metrics:
                        metrics = complex_metrics(pred_np, raw_np, interf_np, params)
                    else:
                        metrics = fast_metrics(pred_np, raw_np, interf_np)
                    records_by_key[key].append(metrics)

    summaries: list[dict[str, Any]] = []
    configs_by_key = {config_key(config): config for config in configs}
    for key, records in records_by_key.items():
        metrics = aggregate(records)
        summaries.append(
            {
                "key": key,
                "score": score_summary(metrics),
                "count": len(records),
                **configs_by_key[key],
                "metrics": metrics,
            }
        )
    summaries.sort(key=lambda item: item["score"], reverse=True)

    payload: dict[str, Any] = {
        "cache": args.cache,
        "limit": args.limit,
        "background_checkpoint": args.background_checkpoint,
        "background_anchor_checkpoint": args.background_anchor_checkpoint,
        "peak_checkpoint": args.peak_checkpoint,
        "peak_anchor_checkpoint": args.peak_anchor_checkpoint,
        "background_nfe": args.background_nfe,
        "peak_nfe": args.peak_nfe,
        "stft_params": asdict(params),
        "summaries": summaries,
    }
    (out_dir / "sweep_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    with (out_dir / "sweep_table.jsonl").open("w", encoding="utf-8") as handle:
        for item in summaries:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"top": summaries[:10]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
