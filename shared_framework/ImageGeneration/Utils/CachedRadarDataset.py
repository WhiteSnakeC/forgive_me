"""PyTorch dataset for cached mmWave STFT restoration tensors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class CachedStftDataset(torch.utils.data.Dataset):
    """Load precomputed paired STFT tensors from ``build_stft_cache.py`` output."""

    def __init__(self, cache_dir: str | Path, *, return_scale: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.return_scale = return_scale
        metadata_path = self.cache_dir / "metadata.json"
        with metadata_path.open("r", encoding="utf-8") as handle:
            self.metadata: dict[str, Any] = json.load(handle)

        self.raw_stft = np.load(self.cache_dir / "raw_stft.npy", mmap_mode="r")
        self.interf_stft = np.load(self.cache_dir / "interf_stft.npy", mmap_mode="r")
        self.pair_scale = np.load(self.cache_dir / "pair_scale.npy", mmap_mode="r")

        if self.raw_stft.shape != self.interf_stft.shape:
            raise ValueError(
                f"raw/interf cache shape mismatch: {self.raw_stft.shape} vs {self.interf_stft.shape}"
            )
        if self.raw_stft.shape[0] != self.pair_scale.shape[0]:
            raise ValueError(
                f"scale count mismatch: {self.raw_stft.shape[0]} vs {self.pair_scale.shape[0]}"
            )

    def __len__(self) -> int:
        return int(self.raw_stft.shape[0])

    def __getitem__(self, index: int):
        raw = torch.from_numpy(np.array(self.raw_stft[index], copy=True))
        interf = torch.from_numpy(np.array(self.interf_stft[index], copy=True))
        if not self.return_scale:
            return raw, interf
        scale = torch.tensor(float(self.pair_scale[index]), dtype=torch.float32)
        return raw, interf, scale

