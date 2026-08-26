import unittest

import torch

from scripts.benchmark_flow_peak_blend_end_to_end_latency import flow_blend_predict


class DummyFlow(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        del x_t, t
        return torch.full_like(condition, self.value)


class BenchmarkFlowPeakBlendEndToEndLatencyTest(unittest.TestCase):
    def test_flow_blend_predict_preserves_input_shape(self) -> None:
        interf = torch.zeros(1, 2, 8, 5)
        pred = flow_blend_predict(
            interf,
            background_model=DummyFlow(0.0),
            peak_model=DummyFlow(1.0),
            background_anchor_model=None,
            peak_anchor_model=None,
            background_nfe=1,
            peak_nfe=1,
            gate_mode="line",
            gate_source="peak",
            freq_quantile=0.9,
            pixel_quantile=0.99,
            freq_radius=0,
            blend_alpha=1.0,
        )

        self.assertEqual(tuple(pred.shape), tuple(interf.shape))


if __name__ == "__main__":
    unittest.main()
