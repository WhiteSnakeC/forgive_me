import unittest

import numpy as np
import torch

from scripts.run_flow_peak_blend_restoration import load_time_arrays, restore_sample
from scripts.eval_residual_baseline import StftParams


class ZeroFlow(torch.nn.Module):
    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        del x_t, t
        return torch.zeros_like(condition)


class RunFlowPeakBlendRestorationTest(unittest.TestCase):
    def test_restore_sample_returns_stft_and_time(self) -> None:
        params = StftParams(fs=1.0, nperseg=8, noverlap=4, nfft=16)
        interf_time = np.ones(32, dtype=np.complex64)

        pred_stft, restored_time = restore_sample(
            background_model=ZeroFlow(),
            peak_model=ZeroFlow(),
            background_anchor_model=None,
            peak_anchor_model=None,
            interf_time=interf_time,
            params=params,
            device=torch.device("cpu"),
            background_nfe=1,
            peak_nfe=1,
            gate_mode="line",
            gate_source="difference",
            freq_quantile=0.9,
            pixel_quantile=0.99,
            freq_radius=0,
            blend_alpha=1.0,
        )

        self.assertEqual(pred_stft.shape[0], 2)
        self.assertEqual(restored_time.shape[-1], interf_time.shape[-1])


if __name__ == "__main__":
    unittest.main()
