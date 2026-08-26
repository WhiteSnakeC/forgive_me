import unittest

import torch

from ImageGeneration.baselines.residual_unet import (
    ConditionalVelocityUNet,
    FastLineGateDetector,
    LineGateDetector,
    PeakGatedSpectrogramUNet,
    ResidualSpectrogramUNet,
    apply_line_frequency_prior,
    apply_line_continuity_floor,
    attenuate_outside_frequency_prior,
    boost_line_gate_with_prior_nms,
    detector_logits_to_gate,
    line_gate_detector_features,
    line_gate_detector_loss,
    line_mask_frequency_target,
    peak_gated_forward_with_gate_control,
    raw_persistent_line_mask,
    restoration_loss,
)


class ResidualBaselineTest(unittest.TestCase):
    def test_model_preserves_odd_stft_width(self) -> None:
        model = ResidualSpectrogramUNet(base_channels=8)
        interf = torch.randn(2, 2, 512, 129)

        pred = model(interf)

        self.assertEqual(tuple(pred.shape), tuple(interf.shape))

    def test_restoration_loss_has_expected_keys(self) -> None:
        raw = torch.randn(2, 2, 32, 17)
        interf = torch.randn(2, 2, 32, 17)
        pred = torch.randn(2, 2, 32, 17)

        loss, metrics = restoration_loss(pred, raw, interf)

        self.assertTrue(torch.isfinite(loss))
        self.assertIn("loss_complex_l1", metrics)
        self.assertIn("loss_interference_suppression", metrics)
        self.assertIn("loss_peak_mag_l1", metrics)
        self.assertIn("pred_mse", metrics)
        self.assertIn("input_mse", metrics)

    def test_conditional_velocity_model_preserves_shape(self) -> None:
        model = ConditionalVelocityUNet(base_channels=8)
        x_t = torch.randn(2, 2, 512, 129)
        condition = torch.randn(2, 2, 512, 129)
        t = torch.rand(2)

        velocity = model(x_t, condition, t)

        self.assertEqual(tuple(velocity.shape), tuple(x_t.shape))

    def test_conditional_velocity_positive_condition_preserves_shape(self) -> None:
        model = ConditionalVelocityUNet(base_channels=8, positive_condition_channels=1)
        x_t = torch.randn(2, 2, 16, 9)
        condition = torch.randn(2, 2, 16, 9)
        positive_condition = torch.randn(2, 1, 16, 1)
        t = torch.rand(2)

        velocity = model(x_t, condition, t, positive_condition=positive_condition)

        self.assertEqual(tuple(velocity.shape), tuple(x_t.shape))

    def test_conditional_velocity_line_aux_returns_frequency_logits(self) -> None:
        model = ConditionalVelocityUNet(base_channels=8, positive_condition_channels=1, line_aux=True)
        x_t = torch.randn(2, 2, 16, 9)
        condition = torch.randn(2, 2, 16, 9)
        positive_condition = torch.randn(2, 1, 16, 1)
        t = torch.rand(2)

        velocity, aux = model(x_t, condition, t, positive_condition=positive_condition, return_aux=True)

        self.assertEqual(tuple(velocity.shape), tuple(x_t.shape))
        self.assertEqual(tuple(aux["line_logits"].shape), (2, 1, 16, 1))
        self.assertEqual(tuple(aux["line_logits_map"].shape), (2, 1, 16, 9))

    def test_peak_gated_model_preserves_shape_and_returns_gate(self) -> None:
        model = PeakGatedSpectrogramUNet(base_channels=8)
        interf = torch.randn(2, 2, 512, 129)

        pred, aux = model(interf, return_aux=True)

        self.assertEqual(tuple(pred.shape), tuple(interf.shape))
        self.assertEqual(tuple(aux["gate_logits"].shape), (2, 1, 512, 129))

    def test_peak_gated_gate_control_can_threshold_gate(self) -> None:
        interf = torch.zeros(1, 2, 1, 2)
        background_residual = torch.ones_like(interf)
        peak_residual = torch.full_like(interf, 10.0)
        gate_logits = torch.tensor([[[[-2.0, 2.0]]]])

        pred = peak_gated_forward_with_gate_control(
            interf,
            background_residual,
            peak_residual,
            gate_logits,
            gate_threshold=0.5,
        )

        self.assertAlmostEqual(float(pred[0, 0, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(pred[0, 0, 0, 1]), 11.0, places=6)

    def test_raw_persistent_line_mask_selects_full_frequency_line(self) -> None:
        raw = torch.zeros(1, 2, 4, 5)
        raw[:, :, 2, :] = 2.0

        mask = raw_persistent_line_mask(raw, freq_quantile=0.75)

        self.assertEqual(tuple(mask.shape), (1, 1, 4, 5))
        self.assertTrue(torch.all(mask[:, :, 2, :] == 1.0))
        self.assertTrue(torch.all(mask[:, :, 0, :] == 0.0))

    def test_line_gate_detector_preserves_frequency_logits(self) -> None:
        interf = torch.randn(2, 2, 16, 9)
        background = torch.randn(2, 2, 16, 9)
        peak = torch.randn(2, 2, 16, 9)
        model = LineGateDetector(base_channels=4)

        features = line_gate_detector_features(interf, background, peak)
        logits = model(features)
        gate = detector_logits_to_gate(logits, width=interf.shape[-1], threshold=0.5)

        self.assertEqual(tuple(features.shape), (2, 8, 16, 9))
        self.assertEqual(tuple(logits.shape), (2, 1, 16, 1))
        self.assertEqual(tuple(gate.shape), tuple(interf.shape))

    def test_line_gate_detector_loss_is_finite(self) -> None:
        raw = torch.zeros(2, 2, 16, 9)
        raw[:, :, 4, :] = 2.0
        logits = torch.randn(2, 1, 16, 1)
        target = line_mask_frequency_target(raw, freq_quantile=0.9)

        loss, metrics = line_gate_detector_loss(logits, target)

        self.assertTrue(torch.isfinite(loss))
        self.assertIn("loss_focal", metrics)
        self.assertIn("loss_tversky", metrics)
        self.assertEqual(tuple(target.shape), (2, 1, 16, 1))

    def test_fast_line_gate_detector_preserves_frequency_logits(self) -> None:
        features = torch.randn(2, 8, 16, 9)
        model = FastLineGateDetector(base_channels=4)

        logits = model(features)

        self.assertEqual(tuple(logits.shape), (2, 1, 16, 1))

    def test_line_continuity_floor_raises_weak_bins_only_inside_gate(self) -> None:
        pred = torch.zeros(1, 2, 3, 4)
        pred[:, 0, 1, :] = torch.tensor([1.0, 0.1, 1.0, 0.1])
        reference = torch.zeros_like(pred)
        reference[:, 0, 1, :] = 1.0
        gate = torch.zeros_like(pred)
        gate[:, :, 1, :] = 1.0

        filled = apply_line_continuity_floor(pred, reference, gate, floor_ratio=0.5, quantile=0.5)

        self.assertGreaterEqual(float(filled[0, 0, 1, 1]), 0.499)
        self.assertEqual(float(filled[0, 0, 0, :].sum()), 0.0)

    def test_line_frequency_prior_masks_out_of_band_gate(self) -> None:
        gate = torch.ones(1, 2, 6, 3)

        masked = apply_line_frequency_prior(gate, min_bin=2, max_bin=4)

        self.assertEqual(float(masked[:, :, :2, :].sum()), 0.0)
        self.assertEqual(float(masked[:, :, 5:, :].sum()), 0.0)
        self.assertEqual(float(masked[:, :, 2:5, :].sum()), 18.0)

    def test_prior_nms_boost_promotes_separated_detector_lines(self) -> None:
        gate = torch.zeros(1, 2, 8, 3)
        gate[:, :, 2, :] = 0.2
        gate[:, :, 6, :] = 0.1

        boosted = boost_line_gate_with_prior_nms(
            gate,
            topk=2,
            radius=1,
            boost=0.5,
            min_bin=1,
            max_bin=6,
        )

        self.assertGreaterEqual(float(boosted[0, 0, 1, 0]), 0.5)
        self.assertGreaterEqual(float(boosted[0, 0, 2, 0]), 0.5)
        self.assertGreaterEqual(float(boosted[0, 0, 6, 0]), 0.5)
        self.assertEqual(float(boosted[0, 0, 7, 0]), 0.0)

    def test_attenuate_outside_frequency_prior_preserves_target_band(self) -> None:
        pred = torch.ones(1, 2, 5, 3)

        attenuated = attenuate_outside_frequency_prior(
            pred,
            min_bin=1,
            max_bin=3,
            outside_scale=0.25,
        )

        self.assertEqual(float(attenuated[:, :, 1:4, :].sum()), 18.0)
        self.assertEqual(float(attenuated[:, :, :1, :].sum()), 1.5)
        self.assertEqual(float(attenuated[:, :, 4:, :].sum()), 1.5)


if __name__ == "__main__":
    unittest.main()
