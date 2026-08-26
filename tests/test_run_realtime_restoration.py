import unittest

import numpy as np
import torch

from scripts.eval_residual_baseline import StftParams
from scripts.run_realtime_restoration import (
    direct_time_metrics,
    parse_sample_indices,
    restore_sample,
)


class IdentityModel(torch.nn.Module):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class RunRealtimeRestorationTest(unittest.TestCase):
    def test_parse_sample_indices(self) -> None:
        self.assertEqual(parse_sample_indices("0, 2,5"), [0, 2, 5])
        with self.assertRaises(ValueError):
            parse_sample_indices("")
        with self.assertRaises(ValueError):
            parse_sample_indices("-1")

    def test_direct_time_metrics_reports_improvement(self) -> None:
        raw = np.ones(4, dtype=np.complex128)
        interf = np.zeros(4, dtype=np.complex128)
        pred = np.ones(4, dtype=np.complex128) * 0.5

        metrics = direct_time_metrics(pred, raw, interf)

        self.assertLess(metrics["direct_pred_time_nrmse"], metrics["direct_input_time_nrmse"])
        self.assertLess(metrics["direct_pred_time_mae"], metrics["direct_input_time_mae"])

    def test_restore_sample_with_identity_model_returns_finite_outputs(self) -> None:
        params = StftParams()
        sample = np.sin(np.linspace(0, 8 * np.pi, 1024)).astype(np.float64)
        sample = sample + 1j * np.cos(np.linspace(0, 4 * np.pi, 1024))

        pred_stft, restored_time = restore_sample(
            IdentityModel(),
            sample,
            params=params,
            device=torch.device("cpu"),
            gate_threshold=None,
            gate_temperature=1.0,
        )

        self.assertEqual(pred_stft.shape, (2, 512, 129))
        self.assertEqual(restored_time.shape, (1024,))
        self.assertTrue(np.isfinite(pred_stft).all())
        self.assertTrue(np.isfinite(restored_time).all())


if __name__ == "__main__":
    unittest.main()
