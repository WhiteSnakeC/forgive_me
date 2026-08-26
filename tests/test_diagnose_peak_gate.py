import unittest

import torch

from scripts.diagnose_peak_gate import aggregate_gate_stats, gate_stats_for_batch


class DiagnosePeakGateTest(unittest.TestCase):
    def test_gate_stats_separates_peak_and_nonpeak_regions(self) -> None:
        gate = torch.tensor([[[[0.9, 0.1], [0.8, 0.2]]]], dtype=torch.float32)
        peak_mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]], dtype=torch.float32)

        stats = gate_stats_for_batch(gate, peak_mask)

        self.assertAlmostEqual(stats["gate_peak_sum"], 1.7)
        self.assertAlmostEqual(stats["gate_nonpeak_sum"], 0.3)
        self.assertEqual(stats["peak_count"], 2.0)
        self.assertEqual(stats["nonpeak_count"], 2.0)

    def test_aggregate_gate_stats_reports_means_and_contrast(self) -> None:
        stats = aggregate_gate_stats(
            [
                {
                    "gate_peak_sum": 2.0,
                    "gate_nonpeak_sum": 1.0,
                    "peak_count": 2.0,
                    "nonpeak_count": 4.0,
                    "sample_count": 1.0,
                    "bin_count": 6.0,
                }
            ]
        )

        self.assertAlmostEqual(stats["gate_peak_mean"], 1.0)
        self.assertAlmostEqual(stats["gate_nonpeak_mean"], 0.25)
        self.assertAlmostEqual(stats["gate_contrast"], 0.75)
        self.assertAlmostEqual(stats["peak_fraction"], 2.0 / 6.0)


if __name__ == "__main__":
    unittest.main()
