#!/usr/bin/env python3
"""Run the clean-split two-stage peak-aware student curriculum."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_peak_aware_student.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_residual_baseline.py"


@dataclass(frozen=True)
class CurriculumConfig:
    train_cache: str
    eval_cache: str
    work_dir: str
    teacher_checkpoint: str
    anchor_checkpoint: str
    device: str = "cuda"
    batch_size: int = 8
    num_workers: int = 2
    base_channels: int = 16
    teacher_nfe: int = 4
    train_start_index: int = 0
    max_train_samples: int = 800
    eval_start_index: int = 800
    max_eval_samples: int = 200
    train_indices: str | None = None
    eval_indices: str | None = None
    latency_warmup: int = 10
    latency_iters: int = 30
    test_cache: str | None = None
    run_final_eval: bool = False
    final_gate_temperature: float = 1.5


@dataclass(frozen=True)
class StageCommand:
    name: str
    command: list[str]


@dataclass(frozen=True)
class StageSpec:
    name: str
    epochs: int
    lr: float
    peak_mask_mode: str
    teacher_background: float
    interference_background: float
    raw_peak_complex: float
    peak_mag: float
    global_raw: float
    gate_bce: float
    background_branch: float
    peak_branch: float
    gate_nonpeak: float = 0.0
    peak_branch_background: float = 0.0
    line_freq_quantile: float = 0.985


DEFAULT_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        name="stage_a_pixel_gate",
        epochs=10,
        lr=2e-4,
        peak_mask_mode="pixel",
        teacher_background=4.0,
        interference_background=10.0,
        raw_peak_complex=2.0,
        peak_mag=1.0,
        global_raw=0.8,
        gate_bce=1.0,
        background_branch=2.5,
        peak_branch=1.5,
    ),
    StageSpec(
        name="stage_b_hybrid",
        epochs=6,
        lr=5e-5,
        peak_mask_mode="hybrid",
        teacher_background=8.0,
        interference_background=14.0,
        raw_peak_complex=1.2,
        peak_mag=0.5,
        global_raw=1.5,
        gate_bce=0.7,
        background_branch=5.0,
        peak_branch=0.8,
    ),
    StageSpec(
        name="stage_b2_hybrid",
        epochs=6,
        lr=3e-5,
        peak_mask_mode="hybrid",
        teacher_background=8.0,
        interference_background=14.0,
        raw_peak_complex=1.2,
        peak_mag=0.5,
        global_raw=1.5,
        gate_bce=0.7,
        background_branch=5.0,
        peak_branch=0.8,
    ),
    StageSpec(
        name="stage_b3_hybrid",
        epochs=6,
        lr=2e-5,
        peak_mask_mode="hybrid",
        teacher_background=7.0,
        interference_background=13.0,
        raw_peak_complex=1.5,
        peak_mag=0.7,
        global_raw=1.2,
        gate_bce=0.8,
        background_branch=4.0,
        peak_branch=1.0,
    ),
    StageSpec(
        name="stage_c_leak",
        epochs=4,
        lr=1e-5,
        peak_mask_mode="hybrid",
        teacher_background=7.0,
        interference_background=13.0,
        raw_peak_complex=1.5,
        peak_mag=0.7,
        global_raw=1.2,
        gate_bce=0.8,
        background_branch=4.0,
        peak_branch=1.0,
        gate_nonpeak=0.3,
        peak_branch_background=0.2,
    ),
)


def add_common_train_args(command: list[str], config: CurriculumConfig, stage_dir: Path) -> None:
    command.extend(
        [
            "--train-cache",
            config.train_cache,
            "--eval-cache",
            config.eval_cache,
            "--work-dir",
            str(stage_dir),
            "--teacher-checkpoint",
            config.teacher_checkpoint,
            "--anchor-checkpoint",
            config.anchor_checkpoint,
            "--device",
            config.device,
            "--batch-size",
            str(config.batch_size),
            "--num-workers",
            str(config.num_workers),
            "--base-channels",
            str(config.base_channels),
            "--teacher-nfe",
            str(config.teacher_nfe),
            "--train-start-index",
            str(config.train_start_index),
            "--max-train-samples",
            str(config.max_train_samples),
            "--eval-start-index",
            str(config.eval_start_index),
            "--max-eval-samples",
            str(config.max_eval_samples),
            "--latency-warmup",
            str(config.latency_warmup),
            "--latency-iters",
            str(config.latency_iters),
        ]
    )
    if config.train_indices is not None:
        command.extend(["--train-indices", config.train_indices])
    if config.eval_indices is not None:
        command.extend(["--eval-indices", config.eval_indices])


def build_stage_commands(config: CurriculumConfig) -> list[StageCommand]:
    work_dir = Path(config.work_dir)
    commands: list[StageCommand] = []
    previous_checkpoint: Path | None = None
    for spec in DEFAULT_STAGES:
        stage_dir = work_dir / spec.name
        command = [sys.executable, str(TRAIN_SCRIPT)]
        add_common_train_args(command, config, stage_dir)
        command.extend(
            [
                "--epochs",
                str(spec.epochs),
                "--lr",
                str(spec.lr),
                "--loss-teacher-background",
                str(spec.teacher_background),
                "--loss-interference-background",
                str(spec.interference_background),
                "--loss-raw-peak-complex",
                str(spec.raw_peak_complex),
                "--loss-peak-mag",
                str(spec.peak_mag),
                "--loss-global-raw",
                str(spec.global_raw),
                "--loss-gate-bce",
                str(spec.gate_bce),
                "--loss-background-branch",
                str(spec.background_branch),
                "--loss-peak-branch",
                str(spec.peak_branch),
                "--loss-gate-nonpeak",
                str(spec.gate_nonpeak),
                "--loss-peak-branch-background",
                str(spec.peak_branch_background),
                "--peak-mask-mode",
                spec.peak_mask_mode,
                "--line-freq-quantile",
                str(spec.line_freq_quantile),
            ]
        )
        if previous_checkpoint is not None:
            command.extend(["--init-checkpoint", str(previous_checkpoint)])
        commands.append(StageCommand(spec.name, command))
        previous_checkpoint = stage_dir / "best.pt"

    if config.run_final_eval:
        if config.test_cache is None:
            raise ValueError("--test-cache is required when --run-final-eval is set")
        final_dir = work_dir / "final_eval_test_recorded_temp1p5"
        final_checkpoint = previous_checkpoint
        if final_checkpoint is None:
            raise ValueError("no checkpoint produced by curriculum")
        commands.append(
            StageCommand(
                "final_eval_test_recorded",
                [
                    sys.executable,
                    str(EVAL_SCRIPT),
                    "--cache",
                    config.test_cache,
                    "--checkpoint",
                    str(final_checkpoint),
                    "--out",
                    str(final_dir),
                    "--device",
                    config.device,
                    "--batch-size",
                    str(config.batch_size),
                    "--num-workers",
                    str(config.num_workers),
                    "--save-first",
                    "4",
                    "--gate-temperature",
                    str(config.final_gate_temperature),
                ],
            )
        )
    return commands


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--eval-cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--anchor-checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--teacher-nfe", type=int, default=4)
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=800)
    parser.add_argument("--eval-start-index", type=int, default=800)
    parser.add_argument("--max-eval-samples", type=int, default=200)
    parser.add_argument("--train-indices", default=None)
    parser.add_argument("--eval-indices", default=None)
    parser.add_argument("--test-cache", default=None)
    parser.add_argument("--run-final-eval", action="store_true")
    parser.add_argument("--final-gate-temperature", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> CurriculumConfig:
    return CurriculumConfig(
        train_cache=args.train_cache,
        eval_cache=args.eval_cache,
        work_dir=args.work_dir,
        teacher_checkpoint=args.teacher_checkpoint,
        anchor_checkpoint=args.anchor_checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        base_channels=args.base_channels,
        teacher_nfe=args.teacher_nfe,
        train_start_index=args.train_start_index,
        max_train_samples=args.max_train_samples,
        eval_start_index=args.eval_start_index,
        max_eval_samples=args.max_eval_samples,
        train_indices=args.train_indices,
        eval_indices=args.eval_indices,
        test_cache=args.test_cache,
        run_final_eval=args.run_final_eval,
        final_gate_temperature=args.final_gate_temperature,
    )


def main() -> int:
    args = parse_args()
    config = config_from_args(args)
    work_dir = Path(config.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    commands = build_stage_commands(config)
    manifest = {
        "config": asdict(config),
        "stages": [{"name": stage.name, "command": stage.command} for stage in commands],
    }
    with (work_dir / "curriculum_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    for stage in commands:
        print(json.dumps({"stage": stage.name, "command": stage.command}, ensure_ascii=False), flush=True)
        subprocess.run(stage.command, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
