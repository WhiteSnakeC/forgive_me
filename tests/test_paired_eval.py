import unittest

import numpy as np

from scripts.eval_residual_baseline import (
    StftParams,
    line_target_metrics,
    line_peak_metrics,
    phase_mae,
    time_domain_nrmse,
)


class PairedEvalTest(unittest.TestCase):
    def test_phase_mae_wraps_angle_difference(self) -> None:
        raw = np.exp(1j * np.array([np.pi - 0.1]))
        pred = np.exp(1j * np.array([-np.pi + 0.1]))

        error = phase_mae(pred, raw)

        self.assertAlmostEqual(error, 0.2, places=5)

    def test_time_domain_nrmse_zero_for_identical_stft(self) -> None:
        stft = np.ones((16, 9), dtype=np.complex64)

        error = time_domain_nrmse(
            stft,
            stft,
            StftParams(fs=1.0, nperseg=8, noverlap=4, nfft=16),
        )

        self.assertAlmostEqual(error, 0.0, places=6)

    def test_line_peak_metrics_tracks_persistent_frequency_line(self) -> None:
        raw = np.ones((4, 5), dtype=np.complex64)
        pred = raw.copy()
        raw[2, :] = 10.0
        pred[2, :] = 5.0

        metrics = line_peak_metrics(pred, raw, freq_quantile=0.75)

        self.assertAlmostEqual(metrics["pred_line_peak_mag_ratio"], 0.5, places=6)
        self.assertAlmostEqual(metrics["raw_line_peak_mag_mean"], 10.0, places=6)

    def test_line_target_metrics_penalizes_extra_and_missing_lines(self) -> None:
        raw = np.ones((8, 6), dtype=np.complex64)
        pred = np.ones((8, 6), dtype=np.complex64)
        raw[2, :] = 10.0
        raw[5, :] = 9.0
        pred[2, :] = 10.0
        pred[7, :] = 10.0

        metrics = line_target_metrics(pred, raw, freq_quantile=0.75, match_radius=1)

        self.assertEqual(metrics["raw_line_target_count"], 2.0)
        self.assertEqual(metrics["pred_line_target_count"], 2.0)
        self.assertEqual(metrics["pred_line_target_match_count"], 1.0)
        self.assertAlmostEqual(metrics["pred_line_target_recall"], 0.5, places=6)
        self.assertAlmostEqual(metrics["pred_line_target_precision"], 0.5, places=6)
        self.assertLess(metrics["pred_line_target_bin_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
