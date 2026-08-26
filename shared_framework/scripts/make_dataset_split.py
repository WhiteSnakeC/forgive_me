#!/usr/bin/env python3
"""Create deterministic train/eval index splits for cached restoration datasets."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset


def build_split(length: int, train_count: int, eval_count: int, seed: int) -> dict[str, Any]:
    if length <= 0:
        raise ValueError("length must be > 0")
    if train_count <= 0:
        raise ValueError("train_count must be > 0")
    if eval_count <= 0:
        raise ValueError("eval_count must be > 0")
    if train_count + eval_count > length:
        raise ValueError("train_count + eval_count must be <= length")
    indices = list(range(length))
    random.Random(seed).shuffle(indices)
    train_indices = indices[:train_count]
    eval_indices = indices[train_count : train_count + eval_count]
    return {
        "length": length,
        "seed": seed,
        "train_count": train_count,
        "eval_count": eval_count,
        "train_indices": train_indices,
        "eval_indices": eval_indices,
    }


def load_indices(path: str | Path, key: str) -> list[int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload.get(key)
    if not isinstance(values, list) or not all(isinstance(value, int) for value in values):
        raise ValueError(f"{path} does not contain integer list {key!r}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=None, help="Cached dataset directory used to infer length.")
    parser.add_argument("--length", type=int, default=None, help="Dataset length when --cache is not supplied.")
    parser.add_argument("--train-count", type=int, required=True)
    parser.add_argument("--eval-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cache is None and args.length is None:
        raise ValueError("one of --cache or --length is required")
    length = len(CachedStftDataset(args.cache)) if args.cache is not None else int(args.length)
    split = build_split(length, args.train_count, args.eval_count, args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: split[key] for key in ("length", "seed", "train_count", "eval_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
