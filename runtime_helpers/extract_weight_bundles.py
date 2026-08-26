#!/usr/bin/env python3
"""Extract the two final bundled checkpoint files into runnable checkpoint paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def extract_bundle(bundle_path: Path, root: Path) -> list[Path]:
    bundle = torch.load(bundle_path, map_location="cpu")
    written: list[Path] = []
    for item in bundle["weights"].values():
        out = root / item["source_path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(item["checkpoint"], out)
        written.append(out)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=Path(__file__).resolve().parents[1],
        type=Path,
        help="Package root where checkpoint paths should be materialized.",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    bundles = [
        root / "01_visual_best_realtime_flow_hybrid/checkpoints/visual_best_realtime_flow_hybrid_weights.pt",
        root / "02_metric_best_comcnn_aligned_refiner/checkpoints/metric_best_comcnn_aligned_refiner_weights.pt",
    ]
    for bundle in bundles:
        if not bundle.exists():
            raise FileNotFoundError(bundle)
        for path in extract_bundle(bundle, root):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
