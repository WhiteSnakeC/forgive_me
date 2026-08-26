import tempfile
import unittest
from pathlib import Path

from scripts.train_peak_aware_student_curriculum import CurriculumConfig, build_stage_commands


class PeakAwareCurriculumTest(unittest.TestCase):
    def test_default_curriculum_builds_chained_stage_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = CurriculumConfig(
                train_cache="/data/train",
                eval_cache="/data/train",
                work_dir=str(root / "run"),
                teacher_checkpoint="/runs/teacher.pt",
                anchor_checkpoint="/runs/anchor.pt",
                device="cuda",
                train_start_index=0,
                max_train_samples=800,
                eval_start_index=800,
                max_eval_samples=200,
                train_indices="/splits/train_eval.json",
                eval_indices="/splits/train_eval.json",
                test_cache="/data/test",
            )

            stages = build_stage_commands(config)

            self.assertEqual(
                [stage.name for stage in stages],
                ["stage_a_pixel_gate", "stage_b_hybrid", "stage_b2_hybrid", "stage_b3_hybrid", "stage_c_leak"],
            )
            self.assertIn("--peak-mask-mode", stages[0].command)
            self.assertIn("pixel", stages[0].command)
            self.assertIn("hybrid", stages[1].command)
            self.assertNotIn("--init-checkpoint", stages[0].command)
            self.assertIn(str(root / "run" / "stage_a_pixel_gate" / "best.pt"), stages[1].command)
            self.assertIn(str(root / "run" / "stage_b_hybrid" / "best.pt"), stages[2].command)
            self.assertIn(str(root / "run" / "stage_b2_hybrid" / "best.pt"), stages[3].command)
            self.assertIn(str(root / "run" / "stage_b3_hybrid" / "best.pt"), stages[4].command)
            self.assertIn("--loss-gate-nonpeak", stages[4].command)
            self.assertIn("--loss-peak-branch-background", stages[4].command)
            self.assertIn("--train-indices", stages[0].command)
            self.assertIn("--eval-indices", stages[0].command)

    def test_final_eval_command_is_optional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = CurriculumConfig(
                train_cache="/data/train",
                eval_cache="/data/train",
                work_dir=str(root / "run"),
                teacher_checkpoint="/runs/teacher.pt",
                anchor_checkpoint="/runs/anchor.pt",
                device="cuda",
                run_final_eval=True,
                test_cache="/data/test",
            )

            stages = build_stage_commands(config)

            self.assertEqual(stages[-1].name, "final_eval_test_recorded")
            self.assertIn("eval_residual_baseline.py", stages[-1].command[1])
            self.assertIn(str(root / "run" / "stage_c_leak" / "best.pt"), stages[-1].command)
            self.assertIn("--gate-temperature", stages[-1].command)
            self.assertIn("1.5", stages[-1].command)


if __name__ == "__main__":
    unittest.main()
