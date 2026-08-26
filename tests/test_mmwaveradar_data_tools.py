import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.mmwaveradar_data import (
    StftParams,
    audit_dataset,
    build_stft_cache,
)
from ImageGeneration.Utils.CachedRadarDataset import CachedStftDataset


def write_csv(path: Path, rows: list[list[float]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def write_quartet(root: Path, rows: int = 2, cols: int = 32) -> None:
    root.mkdir(parents=True, exist_ok=True)
    base = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    write_csv(root / "interf_real.csv", (base + 1.0).tolist())
    write_csv(root / "interf_imag.csv", (base + 2.0).tolist())
    write_csv(root / "rawdata_real.csv", base.tolist())
    write_csv(root / "rawdata_imag.csv", (base + 0.5).tolist())


class MmwaveradarDataToolsTest(unittest.TestCase):
    def test_audit_dataset_accepts_time_series_quartet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_quartet(root)

            report = audit_dataset(
                root,
                recorded_names=False,
                stft_params=StftParams(fs=1.0, nperseg=8, noverlap=4, nfft=16),
                compute_stft_sample=True,
            )

            self.assertTrue(report["ok"], report)
            self.assertEqual(report["paired_rows"], 2)
            self.assertEqual(report["paired_columns"], 32)
            self.assertEqual(report["stft_sample_shape"][0], 2)
            self.assertEqual(report["stft_sample_shape"][1], 16)

    def test_audit_dataset_reports_mismatched_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_quartet(root)
            write_csv(root / "rawdata_imag.csv", [[1.0] * 32])

            report = audit_dataset(root, compute_stft_sample=False)

            self.assertFalse(report["ok"], report)
            self.assertTrue(any("row count" in error for error in report["errors"]))

    def test_build_stft_cache_writes_arrays_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_root = Path(tmp) / "input"
            output_root = Path(tmp) / "cache"
            write_quartet(input_root)

            metadata = build_stft_cache(
                input_root,
                output_root,
                recorded_names=False,
                stft_params=StftParams(fs=1.0, nperseg=8, noverlap=4, nfft=16),
                dtype="float32",
                limit=2,
            )

            raw = np.load(output_root / "raw_stft.npy")
            interf = np.load(output_root / "interf_stft.npy")
            pair_scale = np.load(output_root / "pair_scale.npy")

            self.assertEqual(raw.shape[0], 2)
            self.assertEqual(raw.shape[1], 2)
            self.assertEqual(raw.shape[2], 16)
            self.assertEqual(raw.shape, interf.shape)
            self.assertEqual(pair_scale.shape, (2,))
            self.assertEqual(metadata["count"], 2)
            self.assertTrue((output_root / "metadata.json").is_file())

    def test_cached_dataset_returns_raw_interf_and_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_root = Path(tmp) / "input"
            output_root = Path(tmp) / "cache"
            write_quartet(input_root)
            build_stft_cache(
                input_root,
                output_root,
                stft_params=StftParams(fs=1.0, nperseg=8, noverlap=4, nfft=16),
                limit=2,
            )

            dataset = CachedStftDataset(output_root, return_scale=True)
            raw, interf, scale = dataset[0]

            self.assertEqual(len(dataset), 2)
            self.assertEqual(tuple(raw.shape), (2, 16, 9))
            self.assertEqual(tuple(interf.shape), (2, 16, 9))
            self.assertGreater(float(scale), 0.0)


if __name__ == "__main__":
    unittest.main()
