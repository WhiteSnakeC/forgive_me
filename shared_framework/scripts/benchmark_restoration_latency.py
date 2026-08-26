#!/usr/bin/env python3
"""Benchmark batch latency for one-step restoration checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset
from scripts.eval_residual_baseline import load_model, predict


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_stats_ms(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("latency values must not be empty")
    array = np.asarray(values, dtype=np.float64)
    return {
        "latency_ms_mean": float(array.mean()),
        "latency_ms_p50": float(np.quantile(array, 0.50)),
        "latency_ms_p95": float(np.quantile(array, 0.95)),
        "latency_ms_p99": float(np.quantile(array, 0.99)),
        "latency_ms_min": float(array.min()),
        "latency_ms_max": float(array.max()),
    }


def benchmark_predictor(
    predictor: Callable[[torch.Tensor], torch.Tensor],
    sample: torch.Tensor,
    *,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float | int | str]:
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if iters <= 0:
        raise ValueError("iters must be > 0")
    timings: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            predictor(sample)
        synchronize(device)
        for _ in range(iters):
            start = time.perf_counter()
            predictor(sample)
            synchronize(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    stats: dict[str, float | int | str] = latency_stats_ms(timings)
    stats.update(
        {
            "warmup": warmup,
            "iters": iters,
            "batch_size": int(sample.shape[0]),
            "device": str(device),
        }
    )
    return stats


def first_interf_batch(cache: str | Path, batch_size: int, num_workers: int, device: torch.device) -> torch.Tensor:
    dataset = CachedStftDataset(cache)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    try:
        _, interf = next(iter(loader))
    except StopIteration as exc:
        raise ValueError(f"empty cache: {cache}") from exc
    return interf.to(device).float()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--gate-threshold", type=float, default=None)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model = load_model(Path(args.checkpoint), args.base_channels, device)
    sample = first_interf_batch(args.cache, args.batch_size, args.num_workers, device)

    def predictor(interf: torch.Tensor) -> torch.Tensor:
        return predict(
            model,
            interf,
            gate_threshold=args.gate_threshold,
            gate_temperature=args.gate_temperature,
        )

    stats = benchmark_predictor(
        predictor,
        sample,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
    )
    payload = {
        "cache": args.cache,
        "checkpoint": args.checkpoint,
        "gate_threshold": args.gate_threshold,
        "gate_temperature": args.gate_temperature,
        "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "latency": stats,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
