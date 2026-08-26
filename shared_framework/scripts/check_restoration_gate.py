#!/usr/bin/env python3
"""Check whether a restoration evaluation summary meets conservative gates."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GateThresholds:
    max_complex_mse: float = 0.0065
    max_time_nrmse: float = 0.95
    min_peak_ratio: float = 0.45
    min_line_peak_ratio: float = 0.45


def read_metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def require_max(metrics: dict[str, Any], key: str, threshold: float, failures: list[str]) -> None:
    value = read_metric(metrics, key)
    if value is None:
        failures.append(f"{key} missing")
    elif value > threshold:
        failures.append(f"{key}={value:.9g} > {threshold:.9g}")


def require_min(metrics: dict[str, Any], key: str, threshold: float, failures: list[str]) -> None:
    value = read_metric(metrics, key)
    if value is None:
        failures.append(f"{key} missing")
    elif value < threshold:
        failures.append(f"{key}={value:.9g} < {threshold:.9g}")


def check_summary(summary_path: str | Path, thresholds: GateThresholds) -> dict[str, Any]:
    path = Path(summary_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    failures: list[str] = []
    require_max(metrics, "pred_complex_mse", thresholds.max_complex_mse, failures)
    require_max(metrics, "pred_time_nrmse", thresholds.max_time_nrmse, failures)
    require_min(metrics, "pred_peak_mag_ratio", thresholds.min_peak_ratio, failures)
    require_min(metrics, "pred_line_peak_mag_ratio", thresholds.min_line_peak_ratio, failures)
    return {
        "summary": str(path),
        "thresholds": asdict(thresholds),
        "metrics": {
            "pred_complex_mse": read_metric(metrics, "pred_complex_mse"),
            "pred_time_nrmse": read_metric(metrics, "pred_time_nrmse"),
            "pred_peak_mag_ratio": read_metric(metrics, "pred_peak_mag_ratio"),
            "pred_line_peak_mag_ratio": read_metric(metrics, "pred_line_peak_mag_ratio"),
        },
        "ok": not failures,
        "failures": failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--max-complex-mse", type=float, default=GateThresholds.max_complex_mse)
    parser.add_argument("--max-time-nrmse", type=float, default=GateThresholds.max_time_nrmse)
    parser.add_argument("--min-peak-ratio", type=float, default=GateThresholds.min_peak_ratio)
    parser.add_argument("--min-line-peak-ratio", type=float, default=GateThresholds.min_line_peak_ratio)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = check_summary(
        args.summary,
        GateThresholds(
            max_complex_mse=args.max_complex_mse,
            max_time_nrmse=args.max_time_nrmse,
            min_peak_ratio=args.min_peak_ratio,
            min_line_peak_ratio=args.min_line_peak_ratio,
        ),
    )
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
