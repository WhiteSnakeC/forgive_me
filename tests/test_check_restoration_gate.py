import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_restoration_gate import GateThresholds, check_summary


def write_summary(path: Path, metrics: dict[str, float]) -> None:
    path.write_text(json.dumps({"metrics": metrics}), encoding="utf-8")


class CheckRestorationGateTest(unittest.TestCase):
    def test_check_summary_passes_when_all_thresholds_met(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            write_summary(
                path,
                {
                    "pred_complex_mse": 0.006,
                    "pred_time_nrmse": 0.92,
                    "pred_peak_mag_ratio": 0.46,
                    "pred_line_peak_mag_ratio": 0.46,
                },
            )

            result = check_summary(path, GateThresholds())

            self.assertTrue(result["ok"], result)
            self.assertEqual(result["failures"], [])

    def test_check_summary_fails_missing_or_bad_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            write_summary(
                path,
                {
                    "pred_complex_mse": 0.008,
                    "pred_time_nrmse": 0.92,
                    "pred_peak_mag_ratio": 0.46,
                },
            )

            result = check_summary(path, GateThresholds())

            self.assertFalse(result["ok"], result)
            self.assertTrue(any("pred_complex_mse" in failure for failure in result["failures"]))
            self.assertTrue(any("pred_line_peak_mag_ratio" in failure for failure in result["failures"]))


if __name__ == "__main__":
    unittest.main()
