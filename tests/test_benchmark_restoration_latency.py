import unittest

import torch

from scripts.benchmark_restoration_latency import benchmark_predictor, latency_stats_ms


class BenchmarkRestorationLatencyTest(unittest.TestCase):
    def test_latency_stats_reports_percentiles(self) -> None:
        stats = latency_stats_ms([1.0, 2.0, 3.0, 4.0])

        self.assertEqual(stats["latency_ms_mean"], 2.5)
        self.assertEqual(stats["latency_ms_min"], 1.0)
        self.assertEqual(stats["latency_ms_max"], 4.0)
        self.assertGreaterEqual(stats["latency_ms_p95"], stats["latency_ms_p50"])

    def test_benchmark_predictor_runs_on_cpu(self) -> None:
        sample = torch.zeros(1, 2, 16, 9)

        def predictor(tensor: torch.Tensor) -> torch.Tensor:
            return tensor + 1.0

        stats = benchmark_predictor(
            predictor,
            sample,
            device=torch.device("cpu"),
            warmup=1,
            iters=2,
        )

        self.assertEqual(stats["warmup"], 1)
        self.assertEqual(stats["iters"], 2)
        self.assertEqual(stats["batch_size"], 1)
        self.assertGreaterEqual(stats["latency_ms_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
