import unittest

import torch

from scripts.train_peak_aware_student import (
    StudentLossWeights,
    balanced_gate_bce,
    build_peak_aware_target,
    make_peak_mask,
    maybe_subset,
    subset_range,
    student_distillation_loss,
)


class PeakAwareStudentTest(unittest.TestCase):
    def test_peak_aware_target_uses_raw_on_peaks_and_teacher_elsewhere(self) -> None:
        raw = torch.zeros(1, 2, 2, 2)
        raw[:, :, 1, 1] = 10.0
        teacher = torch.ones_like(raw)

        target, mask = build_peak_aware_target(raw, teacher, peak_quantile=0.75)

        self.assertEqual(tuple(target.shape), tuple(raw.shape))
        self.assertEqual(tuple(mask.shape), (1, 1, 2, 2))
        self.assertTrue(torch.equal(target[:, :, 1, 1], raw[:, :, 1, 1]))
        self.assertTrue(torch.equal(target[:, :, 0, 0], teacher[:, :, 0, 0]))

    def test_hybrid_peak_mask_combines_pixel_and_line_masks(self) -> None:
        raw = torch.zeros(1, 2, 4, 5)
        raw[:, :, 2, :] = 3.0
        raw[:, :, 0, 0] = 10.0

        mask = make_peak_mask(
            raw,
            peak_quantile=0.99,
            peak_mask_mode="hybrid",
            line_freq_quantile=0.75,
        )

        self.assertEqual(tuple(mask.shape), (1, 1, 4, 5))
        self.assertEqual(float(mask[0, 0, 0, 0]), 1.0)
        self.assertTrue(torch.all(mask[:, :, 2, :] == 1.0))

    def test_student_loss_prefers_teacher_background_and_raw_peaks(self) -> None:
        raw = torch.zeros(1, 2, 2, 2)
        raw[:, :, 1, 1] = 8.0
        interf = torch.full_like(raw, 3.0)
        teacher = torch.ones_like(raw)
        target, _ = build_peak_aware_target(raw, teacher, peak_quantile=0.75)
        gate_logits = torch.zeros(1, 1, 2, 2)
        weights = StudentLossWeights(
            teacher_background=1.0,
            raw_peak_complex=1.0,
            peak_mag=1.0,
            global_raw=0.0,
            gate_bce=0.0,
            peak_quantile=0.75,
        )

        target_loss, target_metrics = student_distillation_loss(
            target,
            raw,
            interf,
            teacher,
            gate_logits,
            weights,
        )
        raw_loss, _ = student_distillation_loss(raw, raw, interf, teacher, gate_logits, weights)

        self.assertLess(float(target_loss), float(raw_loss))
        self.assertIn("loss_teacher_background", target_metrics)
        self.assertIn("loss_raw_peak_complex", target_metrics)
        self.assertIn("loss_peak_mag", target_metrics)

    def test_student_loss_can_supervise_decomposed_branches(self) -> None:
        raw = torch.zeros(1, 2, 2, 2)
        raw[:, :, 1, 1] = 8.0
        interf = torch.full_like(raw, 3.0)
        teacher = torch.ones_like(raw)
        target, _ = build_peak_aware_target(raw, teacher, peak_quantile=0.75)
        background_residual = teacher - interf
        peak_residual = raw - teacher
        gate_logits = torch.zeros(1, 1, 2, 2)
        weights = StudentLossWeights(
            teacher_background=0.0,
            interference_background=0.0,
            raw_peak_complex=0.0,
            peak_mag=0.0,
            global_raw=0.0,
            gate_bce=0.0,
            background_branch=1.0,
            peak_branch=1.0,
            peak_quantile=0.75,
        )

        loss, metrics = student_distillation_loss(
            target,
            raw,
            interf,
            teacher,
            gate_logits,
            weights,
            background_residual=background_residual,
            peak_residual=peak_residual,
        )

        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertAlmostEqual(metrics["loss_background_branch"], 0.0, places=6)
        self.assertAlmostEqual(metrics["loss_peak_branch"], 0.0, places=6)

    def test_student_loss_can_penalize_nonpeak_gate_and_peak_branch_leakage(self) -> None:
        raw = torch.zeros(1, 2, 2, 2)
        raw[:, :, 1, 1] = 8.0
        interf = torch.zeros_like(raw)
        teacher = torch.zeros_like(raw)
        pred = raw.clone()
        gate_logits = torch.tensor([[[[4.0, 4.0], [4.0, 4.0]]]])
        peak_residual = torch.ones_like(raw)
        weights = StudentLossWeights(
            teacher_background=0.0,
            interference_background=0.0,
            raw_peak_complex=0.0,
            peak_mag=0.0,
            global_raw=0.0,
            gate_bce=0.0,
            peak_branch=0.0,
            gate_nonpeak=1.0,
            peak_branch_background=1.0,
            peak_quantile=0.75,
        )

        loss, metrics = student_distillation_loss(
            pred,
            raw,
            interf,
            teacher,
            gate_logits,
            weights,
            peak_residual=peak_residual,
        )

        self.assertGreater(float(loss), 0.0)
        self.assertGreater(metrics["loss_gate_nonpeak"], 0.0)
        self.assertGreater(metrics["loss_peak_branch_background"], 0.0)

    def test_balanced_gate_bce_rewards_positive_and_negative_separation(self) -> None:
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
        neutral_logits = torch.zeros_like(mask)
        separated_logits = torch.tensor([[[[4.0, -4.0], [-4.0, -4.0]]]])

        neutral_loss = balanced_gate_bce(neutral_logits, mask)
        separated_loss = balanced_gate_bce(separated_logits, mask)

        self.assertLess(float(separated_loss), float(neutral_loss))

    def test_subset_range_respects_start_and_limit(self) -> None:
        self.assertEqual(subset_range(length=10, start=3, limit=4), [3, 4, 5, 6])
        self.assertEqual(subset_range(length=10, start=8, limit=10), [8, 9])

    def test_maybe_subset_prefers_explicit_indices(self) -> None:
        subset = maybe_subset(list(range(10)), limit=2, start=5, indices=[7, 3, 1])

        self.assertEqual(list(subset.indices), [7, 3])


if __name__ == "__main__":
    unittest.main()
