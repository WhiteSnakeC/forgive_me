import unittest

import torch

from ImageGeneration.baselines.residual_unet import (
    ConditionalVelocityUNet,
    LossWeights,
    line_false_positive_loss,
    spectral_training_weight,
)
from scripts.train_conditional_flow_teacher import (
    best_eval_value,
    configure_trainable_scope,
    flow_loss,
    guided_velocity,
    load_init_checkpoint,
    maybe_subset,
    subset_range,
)


class ConditionalFlowTeacherTest(unittest.TestCase):
    def test_subset_range(self) -> None:
        self.assertEqual(subset_range(10, start=2, limit=3), [2, 3, 4])
        self.assertEqual(subset_range(3, start=3, limit=2), [])
        with self.assertRaises(ValueError):
            subset_range(10, start=-1, limit=2)

    def test_maybe_subset_prefers_explicit_indices(self) -> None:
        dataset = list(range(10))
        subset = maybe_subset(dataset, limit=2, start=0, indices=[5, 3, 1])

        self.assertEqual(len(subset), 2)
        self.assertEqual(subset[0], 5)
        self.assertEqual(subset[1], 3)

    def test_best_eval_value_uses_configured_nfe_and_metric(self) -> None:
        metrics = {
            "nfe_1": {"pred_mse": 3.0},
            "nfe_2": {"pred_mse": 2.0, "loss": 4.0},
        }

        self.assertEqual(best_eval_value(metrics, 2, "pred_mse"), 2.0)
        with self.assertRaises(KeyError):
            best_eval_value(metrics, 4, "pred_mse")
        with self.assertRaises(KeyError):
            best_eval_value(metrics, 2, "missing")

    def test_flow_loss_can_include_one_step_term(self) -> None:
        torch.manual_seed(0)
        model = ConditionalVelocityUNet(base_channels=4)
        raw = torch.randn(2, 2, 16, 9)
        anchor = torch.randn(2, 2, 16, 9)

        loss, metrics = flow_loss(
            model,
            raw,
            anchor,
            LossWeights(peak_focus=0.0, peak_mag_l1=0.0),
            endpoint_weight=0.5,
            one_step_weight=0.25,
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertIn("one_step_loss", metrics)
        self.assertIn("one_step_pred_mse", metrics)

    def test_flow_loss_can_include_positive_condition_and_line_aux(self) -> None:
        torch.manual_seed(0)
        model = ConditionalVelocityUNet(base_channels=4, positive_condition_channels=1, line_aux=True)
        raw = torch.randn(2, 2, 16, 9)
        anchor = torch.randn(2, 2, 16, 9)

        loss, metrics = flow_loss(
            model,
            raw,
            anchor,
            LossWeights(peak_focus=0.0, peak_mag_l1=0.0),
            endpoint_weight=0.5,
            positive_condition_dropout=0.0,
            line_aux_weight=0.1,
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertIn("line_aux_loss", metrics)
        self.assertIn("line_aux_focal", metrics)
        self.assertIn("line_aux_tversky", metrics)

    def test_guided_velocity_applies_positive_cfg_formula(self) -> None:
        class DummyModel:
            positive_condition_channels = 1

            def __call__(self, x_t, condition, t, positive_condition=None):
                if positive_condition is None or torch.count_nonzero(positive_condition) == 0:
                    return torch.zeros_like(x_t)
                return torch.ones_like(x_t)

        x_t = torch.zeros(1, 2, 4, 3)
        positive_condition = torch.ones(1, 1, 4, 1)

        velocity = guided_velocity(
            DummyModel(),
            x_t,
            x_t,
            torch.tensor([0.5]),
            positive_condition=positive_condition,
            cfg_scale=1.5,
        )

        self.assertTrue(torch.allclose(velocity, torch.full_like(x_t, 1.5)))

    def test_guided_velocity_can_use_self_aux_condition(self) -> None:
        class DummyModel:
            positive_condition_channels = 1

            def __call__(self, x_t, condition, t, positive_condition=None, return_aux=False):
                if return_aux:
                    aux = {"line_logits": torch.full((1, 1, 4, 1), 8.0)}
                    return torch.zeros_like(x_t), aux
                if positive_condition is None:
                    return torch.zeros_like(x_t)
                return torch.ones_like(x_t)

        x_t = torch.zeros(1, 2, 4, 3)

        velocity = guided_velocity(
            DummyModel(),
            x_t,
            x_t,
            torch.tensor([0.5]),
            cfg_scale=1.25,
            self_positive_condition=True,
        )

        self.assertTrue(torch.allclose(velocity, torch.full_like(x_t, 1.25)))

    def test_load_init_checkpoint_returns_epoch(self) -> None:
        model = ConditionalVelocityUNet(base_channels=4)
        path = self.create_temp_checkpoint(model)
        restored = ConditionalVelocityUNet(base_channels=4)

        epoch = load_init_checkpoint(restored, path, torch.device("cpu"))

        self.assertEqual(epoch, 7)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]))

    def test_load_init_checkpoint_allows_old_checkpoint_into_positive_condition_model(self) -> None:
        model = ConditionalVelocityUNet(base_channels=4)
        path = self.create_temp_checkpoint(model)
        restored = ConditionalVelocityUNet(base_channels=4, positive_condition_channels=1, line_aux=True)

        epoch = load_init_checkpoint(restored, path, torch.device("cpu"))

        self.assertEqual(epoch, 7)
        self.assertTrue(torch.equal(model.state_dict()["net.stem.weight"], restored.state_dict()["net.stem.weight"][:, :5]))
        self.assertTrue(torch.count_nonzero(restored.state_dict()["net.stem.weight"][:, 5:]) == 0)

    def test_positive_aux_trainable_scope_masks_old_stem_channels(self) -> None:
        model = ConditionalVelocityUNet(base_channels=4, positive_condition_channels=1, line_aux=True)

        configure_trainable_scope(model, "positive-aux")

        self.assertTrue(model.net.stem.weight.requires_grad)
        self.assertFalse(model.net.stem.bias.requires_grad)
        self.assertFalse(model.net.down1.weight.requires_grad)
        self.assertTrue(model.line_aux_head[-1].weight.requires_grad)

        with torch.no_grad():
            model.net.head.weight.fill_(1.0)
        x_t = torch.randn(1, 2, 8, 5)
        condition = torch.randn(1, 2, 8, 5)
        positive_condition = torch.ones(1, 1, 8, 1)
        velocity = model(x_t, condition, torch.tensor([0.5]), positive_condition=positive_condition)
        velocity.sum().backward()

        grad = model.net.stem.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.count_nonzero(grad[:, :5]) == 0)
        self.assertTrue(torch.count_nonzero(grad[:, 5:]) > 0)

    def test_line_focus_weights_full_frequency_lines(self) -> None:
        raw = torch.ones(1, 2, 8, 4)
        anchor = torch.zeros_like(raw)
        raw[:, :, 3, :] = 10.0

        weights = spectral_training_weight(
            raw,
            anchor,
            LossWeights(raw_focus=0.0, residual_focus=0.0, line_focus=5.0, line_freq_quantile=0.875),
        )

        self.assertTrue(torch.all(weights[0, :, 3, :] > weights[0, :, 0, :]))

    def test_line_false_positive_loss_penalizes_non_target_line_overshoot(self) -> None:
        raw = torch.ones(1, 2, 8, 4)
        raw[:, :, 3, :] = 10.0
        pred = raw.clone()
        clean_loss = line_false_positive_loss(pred, raw, freq_quantile=0.875)

        pred[:, :, 0, :] = 20.0
        noisy_loss = line_false_positive_loss(pred, raw, freq_quantile=0.875)

        self.assertGreater(noisy_loss.item(), clean_loss.item())

    def create_temp_checkpoint(self, model: ConditionalVelocityUNet) -> str:
        import tempfile

        handle = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
        handle.close()
        torch.save({"model": model.state_dict(), "epoch": 7}, handle.name)
        return handle.name


if __name__ == "__main__":
    unittest.main()
