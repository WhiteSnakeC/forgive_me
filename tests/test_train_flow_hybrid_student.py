import unittest

import torch

from scripts.train_flow_hybrid_student import FlowHybridTeacher


class ZeroFlow(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, x_t: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        del x_t, t
        return torch.full_like(condition, self.value)


class ConstantLineDetector(torch.nn.Module):
    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, _, height, _ = features.shape
        return torch.full((batch, 1, height, 1), self.logit, device=features.device)


class FlowHybridStudentTrainTest(unittest.TestCase):
    def test_teacher_predict_preserves_shape(self) -> None:
        interf = torch.zeros(1, 2, 8, 5)
        teacher = FlowHybridTeacher(
            background_model=ZeroFlow(0.0),
            peak_model=ZeroFlow(1.0),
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

        pred = teacher.predict(interf)

        self.assertEqual(tuple(pred.shape), tuple(interf.shape))

    def test_teacher_predict_can_use_detector_gate(self) -> None:
        interf = torch.zeros(1, 2, 8, 5)
        teacher = FlowHybridTeacher(
            background_model=ZeroFlow(0.0),
            peak_model=ZeroFlow(1.0),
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
            line_gate_model=ConstantLineDetector(10.0),
            line_gate_threshold=0.5,
        )

        pred = teacher.predict(interf)

        self.assertTrue(torch.allclose(pred, torch.ones_like(pred)))


if __name__ == "__main__":
    unittest.main()
