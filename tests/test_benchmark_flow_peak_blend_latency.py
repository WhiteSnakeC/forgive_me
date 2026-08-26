import unittest

import numpy as np
import torch

from scripts.benchmark_flow_peak_blend_latency import (
    FlowPeakBlendPredictor,
    benchmark_end_to_end_flow,
)
from scripts.eval_residual_baseline import StftParams


class ZeroVelocityModel(torch.nn.Module):
    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x_t)


def make_predictor() -> FlowPeakBlendPredictor:
    return FlowPeakBlendPredictor(
        background_model=ZeroVelocityModel(),
        background_anchor_model=None,
        peak_model=ZeroVelocityModel(),
        peak_anchor_model=None,
        background_nfe=1,
        peak_nfe=1,
        gate_mode="line",
        gate_source="peak",
        freq_quantile=0.975,
        pixel_quantile=0.995,
        freq_radius=0,
        blend_alpha=1.0,
    )


class BenchmarkFlowPeakBlendLatencyTest(unittest.TestCase):
    def test_predictor_preserves_input_with_zero_velocity_models(self) -> None:
        predictor = make_predictor()
        interf = torch.randn(1, 2, 16, 9)

        pred = predictor(interf)

        self.assertTrue(torch.allclose(pred, interf))

    def test_benchmark_end_to_end_flow_runs_on_cpu(self) -> None:
        predictor = make_predictor()
        sample = np.zeros(1024, dtype=np.complex128)

        stats = benchmark_end_to_end_flow(
            predictor,
            sample,
            params=StftParams(),
            device=torch.device("cpu"),
            warmup=1,
            iters=2,
            transform_backend="scipy-cpu",
        )

        self.assertEqual(stats["scope"], "flow_peak_blend_preloaded_time_sample_cpu_stft_model_istft")
        self.assertEqual(stats["warmup"], 1)
        self.assertEqual(stats["iters"], 2)
        self.assertGreaterEqual(stats["latency_ms_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
