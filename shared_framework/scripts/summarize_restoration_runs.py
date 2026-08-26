#!/usr/bin/env python3
"""Summarize paired restoration evaluation summaries across run folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_COLUMNS = (
    "run",
    "eval",
    "count",
    "nfe",
    "gate_temperature",
    "pred_complex_mse",
    "pred_mag_mse",
    "pred_time_nrmse",
    "pred_peak_mag_ratio",
    "pred_line_peak_mag_ratio",
    "complex_mse_gain",
)


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric_gain(input_value: Any, pred_value: Any) -> float | None:
    input_float = safe_float(input_value)
    pred_float = safe_float(pred_value)
    if input_float is None or pred_float is None or pred_float <= 0:
        return None
    return input_float / pred_float


def format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value)


def infer_run_context(summary_path: Path, runs_root: Path) -> tuple[str, str]:
    relative = summary_path.relative_to(runs_root)
    parts = relative.parts
    if len(parts) < 3:
        return ".", summary_path.parent.name
    return parts[0], parts[-2]


def load_record(summary_path: Path, runs_root: Path) -> dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    run_name, eval_name = infer_run_context(summary_path, runs_root)
    record: dict[str, Any] = {
        "run": run_name,
        "eval": eval_name,
        "summary_path": str(summary_path),
        "count": payload.get("count"),
        "checkpoint": payload.get("checkpoint"),
        "cache": payload.get("cache"),
        "nfe": payload.get("nfe"),
        "gate_threshold": payload.get("gate_threshold"),
        "gate_temperature": payload.get("gate_temperature"),
    }
    for key, value in metrics.items():
        record[key] = value
    record["complex_mse_gain"] = metric_gain(
        metrics.get("input_complex_mse"),
        metrics.get("pred_complex_mse"),
    )
    return record


def collect_records(
    runs_root: Path,
    sort_by: str = "pred_complex_mse",
    descending: bool = False,
    include_glob: str = "**/summary.json",
) -> list[dict[str, Any]]:
    records = [load_record(path, runs_root) for path in sorted(runs_root.glob(include_glob))]

    def sort_value(record: dict[str, Any]) -> float | str | None:
        value = record.get(sort_by)
        numeric = safe_float(value)
        if numeric is not None:
            return numeric
        if value is not None:
            return str(value)
        return None

    present = [record for record in records if sort_value(record) is not None]
    missing = [record for record in records if sort_value(record) is None]
    present.sort(key=lambda record: sort_value(record), reverse=descending)
    return present + missing


def render_markdown_table(records: list[dict[str, Any]], columns: tuple[str, ...] = DEFAULT_COLUMNS) -> str:
    display_names = {
        "gate_temperature": "gate_temp",
    }
    header = [display_names.get(column, column) for column in columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for record in records:
        lines.append("| " + " | ".join(format_cell(record.get(column)) for column in columns) + " |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="ImageGeneration/runs")
    parser.add_argument("--sort-by", default="pred_complex_mse")
    parser.add_argument("--descending", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs_root = Path(args.runs_root)
    records = collect_records(runs_root, sort_by=args.sort_by, descending=args.descending)
    if args.limit is not None:
        records = records[: args.limit]
    markdown = render_markdown_table(records)
    print(markdown, end="")
    if args.markdown_out:
        Path(args.markdown_out).write_text(markdown, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
