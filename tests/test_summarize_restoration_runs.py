import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_restoration_runs import collect_records, render_markdown_table


def write_summary(path: Path, metrics: dict[str, float], **metadata: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"count": 3, "metrics": metrics}
    payload.update(metadata)
    path.write_text(json.dumps(payload), encoding="utf-8")


class SummarizeRestorationRunsTest(unittest.TestCase):
    def test_collect_records_sorts_by_metric_and_keeps_run_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_summary(
                root / "run_b" / "eval_test" / "summary.json",
                {
                    "pred_complex_mse": 0.20,
                    "input_complex_mse": 1.0,
                    "pred_peak_mag_ratio": 0.40,
                    "pred_line_peak_mag_ratio": 0.41,
                },
                nfe=4,
            )
            write_summary(
                root / "run_a" / "eval_test" / "summary.json",
                {
                    "pred_complex_mse": 0.10,
                    "input_complex_mse": 1.0,
                    "pred_peak_mag_ratio": 0.50,
                    "pred_line_peak_mag_ratio": 0.51,
                },
                gate_temperature=1.5,
            )

            records = collect_records(root, sort_by="pred_complex_mse")

            self.assertEqual([record["run"] for record in records], ["run_a", "run_b"])
            self.assertEqual(records[0]["eval"], "eval_test")
            self.assertEqual(records[0]["gate_temperature"], 1.5)
            self.assertAlmostEqual(records[0]["complex_mse_gain"], 10.0)
            self.assertEqual(records[1]["nfe"], 4)

    def test_render_markdown_table_handles_missing_metrics(self) -> None:
        records = [
            {
                "run": "run_a",
                "eval": "eval",
                "count": 2,
                "nfe": None,
                "gate_temperature": None,
                "pred_complex_mse": 0.1,
                "pred_mag_mse": None,
                "pred_time_nrmse": 0.8,
                "pred_peak_mag_ratio": 0.5,
                "pred_line_peak_mag_ratio": 0.52,
                "complex_mse_gain": 4.0,
                "summary_path": "/tmp/run_a/eval/summary.json",
            }
        ]

        markdown = render_markdown_table(records)

        self.assertIn("| run | eval | count | nfe | gate_temp |", markdown)
        self.assertIn("| run_a | eval | 2 | - | - | 0.1 | - | 0.8 | 0.5 | 0.52 | 4 |", markdown)

    def test_collect_records_keeps_missing_sort_metric_last_when_descending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_summary(root / "run_missing" / "eval_test" / "summary.json", {"pred_complex_mse": 0.1})
            write_summary(
                root / "run_low" / "eval_test" / "summary.json",
                {"pred_complex_mse": 0.1, "pred_peak_mag_ratio": 0.25},
            )
            write_summary(
                root / "run_high" / "eval_test" / "summary.json",
                {"pred_complex_mse": 0.1, "pred_peak_mag_ratio": 0.75},
            )

            records = collect_records(root, sort_by="pred_peak_mag_ratio", descending=True)

            self.assertEqual([record["run"] for record in records], ["run_high", "run_low", "run_missing"])


if __name__ == "__main__":
    unittest.main()
