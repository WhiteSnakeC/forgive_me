import unittest

import torch

from scripts.eval_flow_peak_blend import (
    apply_adaptive_line_continuity_floor,
    banded_line_gate,
    blend_predictions,
    hysteresis_detector_gate,
    line_gate,
    make_peak_gate,
    pixel_gate,
    projected_blend_predictions,
)


class EvalFlowPeakBlendTest(unittest.TestCase):
    def test_line_gate_tracks_persistent_frequency(self) -> None:
        source = torch.zeros(1, 2, 5, 4)
        source[:, :, 2, :] = 10.0

        gate = line_gate(source, quantile=0.8, radius=0)

        self.assertEqual(tuple(gate.shape), (1, 2, 5, 4))
        self.assertTrue(torch.all(gate[:, :, 2, :] == 1.0))
        self.assertEqual(float(gate.sum()), 8.0)

    def test_line_gate_radius_expands_frequency_neighbors(self) -> None:
        source = torch.zeros(1, 2, 5, 4)
        source[:, :, 2, :] = 10.0

        gate = line_gate(source, quantile=0.8, radius=1)

        self.assertTrue(torch.all(gate[:, :, 1:4, :] == 1.0))
        self.assertEqual(float(gate.sum()), 24.0)

    def test_pixel_gate_tracks_sparse_high_magnitude_bins(self) -> None:
        source = torch.zeros(1, 2, 4, 4)
        source[:, :, 1, 2] = 20.0

        gate = pixel_gate(source, quantile=0.99)

        self.assertTrue(torch.all(gate[:, :, 1, 2] == 1.0))
        self.assertEqual(float(gate.sum()), 2.0)

    def test_hybrid_blend_uses_peak_only_inside_gate(self) -> None:
        source = torch.zeros(1, 2, 5, 4)
        source[:, :, 2, :] = 10.0
        background = torch.zeros_like(source)
        peak = torch.ones_like(source)
        gate = make_peak_gate(source, mode="line", freq_quantile=0.8, pixel_quantile=0.99, freq_radius=0)

        pred = blend_predictions(background, peak, gate, alpha=1.0)

        self.assertTrue(torch.all(pred[:, :, 2, :] == 1.0))
        self.assertEqual(float(pred[:, :, :2, :].sum()), 0.0)

    def test_banded_line_gate_has_stronger_inner_band(self) -> None:
        source = torch.zeros(1, 2, 8, 4)
        source[:, :, 2, :] = 5.0
        source[:, :, 5, :] = 10.0

        gate = banded_line_gate(
            source,
            inner_quantile=0.875,
            outer_quantile=0.75,
            radius=0,
            outer_alpha_ratio=0.5,
        )

        self.assertTrue(torch.all(gate[:, :, 5, :] == 1.0))
        self.assertTrue(torch.all(gate[:, :, 2, :] == 0.5))

    def test_projected_blend_preserves_parallel_scale(self) -> None:
        background = torch.zeros(1, 2, 1, 2)
        peak = torch.ones_like(background)
        gate = torch.ones_like(background)

        pred = projected_blend_predictions(
            background,
            peak,
            gate,
            reference="peak",
            parallel_scale=0.5,
            orthogonal_scale=2.0,
        )

        self.assertTrue(torch.allclose(pred, torch.full_like(pred, 0.5)))

    def test_hysteresis_detector_gate_keeps_low_bins_near_high_seed(self) -> None:
        logits = torch.full((1, 1, 6, 1), -10.0)
        logits[:, :, 2, :] = 3.0
        logits[:, :, 3, :] = 0.0

        gate = hysteresis_detector_gate(logits, width=4, high=0.9, low=0.4, radius=1)

        self.assertTrue(torch.all(gate[:, :, 2, :] > 0.9))
        self.assertTrue(torch.all(gate[:, :, 3, :] > 0.4))
        self.assertEqual(float(gate[:, :, 0, :].sum()), 0.0)

    def test_adaptive_floor_raises_only_weak_bins(self) -> None:
        pred = torch.zeros(1, 2, 2, 4)
        pred[:, 0, 1, :] = torch.tensor([1.0, 0.1, 1.0, 0.1])
        reference = torch.zeros_like(pred)
        reference[:, 0, 1, :] = 1.0
        gate = torch.zeros_like(pred)
        gate[:, :, 1, :] = 1.0

        filled = apply_adaptive_line_continuity_floor(
            pred,
            reference,
            gate,
            min_ratio=0.2,
            max_ratio=0.6,
            quantile=0.5,
        )

        self.assertGreater(float(filled[0, 0, 1, 1]), 0.19)
        self.assertEqual(float(filled[0, 0, 0, :].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
