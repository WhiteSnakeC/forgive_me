import unittest

import numpy as np
import torch

from scripts.benchmark_end_to_end_restoration_latency import (
    benchmark_end_to_end,
    input_scale_from_stft,
    restore_time_series_once,
    tensor_from_interf_time,
    torch_istft_from_prediction,
    torch_tensor_from_interf_time,
)
from scripts.eval_residual_baseline import StftParams
from scripts.mmwaveradar_data import stack_complex_stft


class IdentityModel(torch.nn.Module):
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class BenchmarkEndToEndRestorationLatencyTest(unittest.TestCase):
    def test_input_scale_uses_interf_only(self) -> None:
        params = StftParams()
        sample = np.ones(1024, dtype=np.complex128) * (2.0 + 1.0j)
        stft_stack = stack_complex_stft(sample, params)

        scale = input_scale_from_stft(stft_stack)

        self.assertGreater(scale, 0.0)
        self.assertAlmostEqual(scale, np.abs(stft_stack[0] + 1j * stft_stack[1]).max())

    def test_restore_time_series_once_returns_finite_signal(self) -> None:
        params = StftParams()
        sample = np.sin(np.linspace(0, 8 * np.pi, 1024)).astype(np.float64)
        sample = sample + 1j * np.zeros_like(sample)

        output = restore_time_series_once(
            IdentityModel(),
            sample,
            params=params,
            device=torch.device("cpu"),
            gate_threshold=None,
            gate_temperature=1.0,
        )

        self.assertGreater(output.shape[0], 0)
        self.assertTrue(np.isfinite(output).all())

    def test_benchmark_end_to_end_runs_on_cpu(self) -> None:
        params = StftParams()
        sample = np.zeros(1024, dtype=np.complex128)

        stats = benchmark_end_to_end(
            IdentityModel(),
            sample,
            params=params,
            device=torch.device("cpu"),
            gate_threshold=None,
            gate_temperature=1.0,
            warmup=1,
            iters=2,
        )

        self.assertEqual(stats["warmup"], 1)
        self.assertEqual(stats["iters"], 2)
        self.assertEqual(stats["batch_size"], 1)
        self.assertEqual(stats["scope"], "preloaded_time_sample_cpu_stft_model_istft")
        self.assertGreaterEqual(stats["latency_ms_mean"], 0.0)
        self.assertGreaterEqual(stats["preprocess_latency_ms_mean"], 0.0)
        self.assertGreaterEqual(stats["model_latency_ms_mean"], 0.0)
        self.assertGreaterEqual(stats["postprocess_latency_ms_mean"], 0.0)

    def test_torch_stft_matches_scipy_training_convention(self) -> None:
        params = StftParams()
        sample = np.sin(np.linspace(0, 8 * np.pi, 1024)).astype(np.float64)
        sample = sample + 1j * np.cos(np.linspace(0, 4 * np.pi, 1024))
        scipy_stack = stack_complex_stft(sample, params)
        scipy_scale = np.abs(scipy_stack[0] + 1j * scipy_stack[1]).max()

        tensor, scale = torch_tensor_from_interf_time(
            torch.from_numpy(sample.astype(np.complex64)),
            params,
        )
        torch_stack = tensor[0].numpy() * float(scale)

        self.assertEqual(tuple(tensor.shape), (1, 2, 512, 129))
        self.assertAlmostEqual(float(scale), float(scipy_scale), places=4)
        self.assertLess(float(np.mean(np.abs(torch_stack - scipy_stack))), 1e-5)

    def test_torch_istft_from_prediction_returns_finite_signal(self) -> None:
        params = StftParams()
        sample = np.sin(np.linspace(0, 8 * np.pi, 1024)).astype(np.float64)
        sample = sample + 1j * np.zeros_like(sample)
        tensor, scale = torch_tensor_from_interf_time(
            torch.from_numpy(sample.astype(np.complex64)),
            params,
        )

        output = torch_istft_from_prediction(tensor, scale, params, length=1024)

        self.assertEqual(tuple(output.shape), (1024,))
        self.assertTrue(torch.isfinite(output.real).all())
        self.assertTrue(torch.isfinite(output.imag).all())

    def test_benchmark_end_to_end_torch_backend_runs_on_cpu(self) -> None:
        params = StftParams()
        sample = torch.zeros(1024, dtype=torch.complex64)

        stats = benchmark_end_to_end(
            IdentityModel(),
            sample,
            params=params,
            device=torch.device("cpu"),
            gate_threshold=None,
            gate_temperature=1.0,
            warmup=1,
            iters=2,
            transform_backend="torch",
        )

        self.assertEqual(stats["scope"], "preloaded_time_sample_torch_stft_model_istft")
        self.assertEqual(stats["transform_backend"], "torch")
        self.assertGreaterEqual(stats["latency_ms_mean"], 0.0)

    def test_tensor_from_interf_time_shape(self) -> None:
        params = StftParams()
        sample = np.zeros(1024, dtype=np.complex128)

        tensor, scale = tensor_from_interf_time(sample, params, torch.device("cpu"))

        self.assertEqual(tuple(tensor.shape), (1, 2, 512, 129))
        self.assertGreater(scale, 0.0)


if __name__ == "__main__":
    unittest.main()
