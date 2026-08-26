"""Utilities for auditing and caching mmWave paired restoration CSV data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


DEFAULT_FILES = {
    "interf_real": "interf_real.csv",
    "interf_imag": "interf_imag.csv",
    "raw_real": "rawdata_real.csv",
    "raw_imag": "rawdata_imag.csv",
}

RECORDED_FILES = {
    "interf_real": "interf_real_sourceNum_recorded.csv",
    "interf_imag": "interf_imag_sourceNum_recorded.csv",
    "raw_real": "rawdata_real_sourceNum_recorded.csv",
    "raw_imag": "rawdata_imag_sourceNum_recorded.csv",
}


@dataclass(frozen=True)
class StftParams:
    """STFT parameters used by the current ImageGeneration data loader."""

    fs: float = 819.2e6 / 16
    nperseg: int = 256
    noverlap: int = 248
    nfft: int = 512
    return_onesided: bool = False


def get_file_names(recorded_names: bool = False) -> dict[str, str]:
    return RECORDED_FILES if recorded_names else DEFAULT_FILES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def has_nul_byte(path: Path) -> bool:
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if b"\x00" in chunk:
                return True
    return False


def read_numeric_csv(path: Path, *, limit: int | None = None) -> np.ndarray:
    kwargs: dict[str, Any] = {"header": None, "dtype": np.float64}
    if limit is not None:
        kwargs["nrows"] = limit
    frame = pd.read_csv(path, **kwargs)
    array = frame.to_numpy(dtype=np.float64, copy=False)
    if array.ndim != 2:
        raise ValueError(f"{path} is not a 2D CSV matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"{path} contains NaN or Inf")
    return array


def stack_complex_stft(values: np.ndarray, params: StftParams) -> np.ndarray:
    _, _, stft_values = signal.stft(
        values,
        fs=params.fs,
        nperseg=params.nperseg,
        noverlap=params.noverlap,
        nfft=params.nfft,
        return_onesided=params.return_onesided,
    )
    stft_values = np.fft.fftshift(stft_values, axes=0)
    return np.stack([stft_values.real, stft_values.imag], axis=0)


def stacked_to_complex(stft_stack: np.ndarray) -> np.ndarray:
    return stft_stack[0] + 1j * stft_stack[1]


def pair_scale(raw_stft: np.ndarray, interf_stft: np.ndarray, eps: float = 1e-8) -> float:
    raw_abs = np.abs(stacked_to_complex(raw_stft)).max()
    interf_abs = np.abs(stacked_to_complex(interf_stft)).max()
    return float(max(raw_abs, interf_abs, eps))


def _file_report(path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
    }
    if not path.is_file():
        return report
    report["bytes"] = path.stat().st_size
    report["sha256"] = sha256_file(path)
    report["has_nul"] = has_nul_byte(path)
    return report


def audit_dataset(
    root: str | Path,
    *,
    recorded_names: bool = False,
    stft_params: StftParams | None = None,
    compute_stft_sample: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Audit paired CSV data without assuming square image layout."""

    root = Path(root)
    stft_params = stft_params or StftParams()
    names = get_file_names(recorded_names)
    report: dict[str, Any] = {
        "ok": True,
        "root": str(root),
        "recorded_names": recorded_names,
        "files": {},
        "errors": [],
        "stft_params": asdict(stft_params),
    }

    arrays: dict[str, np.ndarray] = {}
    for key, filename in names.items():
        path = root / filename
        file_info = _file_report(path)
        report["files"][key] = file_info
        if not file_info["exists"]:
            report["errors"].append(f"missing file: {filename}")
            continue
        if file_info.get("has_nul"):
            report["errors"].append(f"NUL byte found: {filename}")
            continue
        try:
            array = read_numeric_csv(path, limit=limit)
        except Exception as exc:  # noqa: BLE001 - report all parse failures to CLI users.
            report["errors"].append(f"numeric parse failed for {filename}: {exc}")
            continue
        arrays[key] = array
        file_info["shape"] = list(array.shape)

    if len(arrays) == len(names):
        shapes = {key: value.shape for key, value in arrays.items()}
        row_counts = {shape[0] for shape in shapes.values()}
        column_counts = {shape[1] for shape in shapes.values()}
        if len(row_counts) != 1:
            report["errors"].append(f"mismatched row count: {shapes}")
        if len(column_counts) != 1:
            report["errors"].append(f"mismatched column count: {shapes}")
        if len(row_counts) == 1:
            report["paired_rows"] = next(iter(row_counts))
        if len(column_counts) == 1:
            report["paired_columns"] = next(iter(column_counts))

        if compute_stft_sample and not report["errors"]:
            raw = arrays["raw_real"][0] + 1j * arrays["raw_imag"][0]
            interf = arrays["interf_real"][0] + 1j * arrays["interf_imag"][0]
            raw_stft = stack_complex_stft(raw, stft_params)
            interf_stft = stack_complex_stft(interf, stft_params)
            report["stft_sample_shape"] = list(raw_stft.shape)
            report["interf_stft_sample_shape"] = list(interf_stft.shape)
            report["sample_pair_scale"] = pair_scale(raw_stft, interf_stft)

    report["ok"] = not report["errors"]
    return report


def build_stft_cache(
    root: str | Path,
    output_dir: str | Path,
    *,
    recorded_names: bool = False,
    stft_params: StftParams | None = None,
    dtype: str = "float32",
    limit: int | None = None,
) -> dict[str, Any]:
    """Build a memory-mapped STFT cache for paired restoration experiments."""

    root = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stft_params = stft_params or StftParams()

    audit = audit_dataset(
        root,
        recorded_names=recorded_names,
        stft_params=stft_params,
        compute_stft_sample=True,
        limit=limit,
    )
    if not audit["ok"]:
        raise ValueError(f"dataset audit failed: {audit['errors']}")

    names = get_file_names(recorded_names)
    arrays = {
        key: read_numeric_csv(root / filename, limit=limit)
        for key, filename in names.items()
    }
    count = arrays["raw_real"].shape[0]

    first_raw = arrays["raw_real"][0] + 1j * arrays["raw_imag"][0]
    first_interf = arrays["interf_real"][0] + 1j * arrays["interf_imag"][0]
    first_raw_stft = stack_complex_stft(first_raw, stft_params)
    first_interf_stft = stack_complex_stft(first_interf, stft_params)
    stft_shape = first_raw_stft.shape

    np_dtype = np.dtype(dtype)
    raw_cache = np.lib.format.open_memmap(
        output_dir / "raw_stft.npy",
        mode="w+",
        dtype=np_dtype,
        shape=(count, *stft_shape),
    )
    interf_cache = np.lib.format.open_memmap(
        output_dir / "interf_stft.npy",
        mode="w+",
        dtype=np_dtype,
        shape=(count, *stft_shape),
    )
    scale_cache = np.lib.format.open_memmap(
        output_dir / "pair_scale.npy",
        mode="w+",
        dtype=np.float32,
        shape=(count,),
    )

    for index in range(count):
        raw = arrays["raw_real"][index] + 1j * arrays["raw_imag"][index]
        interf = arrays["interf_real"][index] + 1j * arrays["interf_imag"][index]
        raw_stft = first_raw_stft if index == 0 else stack_complex_stft(raw, stft_params)
        interf_stft = first_interf_stft if index == 0 else stack_complex_stft(interf, stft_params)
        scale = pair_scale(raw_stft, interf_stft)
        raw_cache[index] = (raw_stft / scale).astype(np_dtype, copy=False)
        interf_cache[index] = (interf_stft / scale).astype(np_dtype, copy=False)
        scale_cache[index] = scale

    raw_cache.flush()
    interf_cache.flush()
    scale_cache.flush()

    metadata = {
        "root": str(root),
        "recorded_names": recorded_names,
        "count": int(count),
        "csv_columns": int(arrays["raw_real"].shape[1]),
        "stft_shape": list(stft_shape),
        "dtype": str(np_dtype),
        "normalization": "pair_scale=max(abs(raw_stft), abs(interf_stft))",
        "stft_params": asdict(stft_params),
        "files": audit["files"],
        "outputs": {
            "raw_stft": str(output_dir / "raw_stft.npy"),
            "interf_stft": str(output_dir / "interf_stft.npy"),
            "pair_scale": str(output_dir / "pair_scale.npy"),
            "metadata": str(output_dir / "metadata.json"),
        },
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return metadata

