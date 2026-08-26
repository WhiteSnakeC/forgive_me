#!/usr/bin/env python3
"""Build cached STFT tensors for mmWave paired restoration datasets."""

from __future__ import annotations

import argparse
import json
import sys

from mmwaveradar_data import StftParams, build_stft_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Dataset directory containing the CSV quartet.")
    parser.add_argument("--out", required=True, help="Output cache directory.")
    parser.add_argument("--recorded-names", action="store_true", help="Use *_sourceNum_recorded.csv names.")
    parser.add_argument("--limit", type=int, default=None, help="Cache only the first N rows.")
    parser.add_argument("--dtype", default="float32", choices=("float16", "float32"))
    parser.add_argument("--fs", type=float, default=819.2e6 / 16)
    parser.add_argument("--nperseg", type=int, default=256)
    parser.add_argument("--noverlap", type=int, default=248)
    parser.add_argument("--nfft", type=int, default=512)
    parser.add_argument("--onesided", action="store_true", help="Use one-sided STFT output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params = StftParams(
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
        return_onesided=args.onesided,
    )
    metadata = build_stft_cache(
        args.root,
        args.out,
        recorded_names=args.recorded_names,
        stft_params=params,
        dtype=args.dtype,
        limit=args.limit,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
