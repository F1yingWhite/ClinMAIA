"""Training configuration, path resolution and process-local settings."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from clinmaia.config import find_repository_root, load_yaml

ROOT = find_repository_root(Path(__file__))


def resolve_project_path(value: str | os.PathLike[str], *, root: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PEFT LoRA SFT for text and CTG image data.")
    parser.add_argument("--config", required=True, help="Explicit YAML configuration for this training run.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps from YAML.")
    parser.add_argument("--output-dir", default=None, help="Override training.output_dir from YAML.")
    parser.add_argument(
        "--resume-from-checkpoint", default=None, help="Override training.resume_from_checkpoint from YAML."
    )
    parser.add_argument(
        "--no-auto-resume",
        action="store_true",
        help="Do not automatically resume from the latest checkpoint in training.output_dir.",
    )
    parser.add_argument("--no-eval", action="store_true", help="Disable evaluation for smoke tests.")
    parser.add_argument(
        "--data-preflight-report", help="Validate numeric training data on CPU and exit before weight loading."
    )
    return parser.parse_args(argv)


def load_config(path: str) -> dict[str, Any]:
    config = load_yaml(path)
    for section in ("model", "data", "peft", "training"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Training config requires a {section!r} mapping: {path}")
    return config


def assert_path(path: str, name: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing {name}: {path}")


def require_sft_objective(config: dict[str, Any]) -> None:
    """Reject objective settings outside the retained assistant-token SFT method."""
    if config["training"].get("loss_objective", "sft") != "sft":
        raise ValueError("The retained LoRA method requires training.loss_objective=sft")


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def process_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def is_main_process() -> bool:
    return process_rank() == 0


def configure_wandb(train_cfg: dict[str, Any]) -> None:
    report_to = train_cfg.get("report_to", "none")
    if report_to != "wandb" and not (isinstance(report_to, list) and "wandb" in report_to):
        return
    if train_cfg.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", str(train_cfg["wandb_project"]))
    if train_cfg.get("wandb_run_name"):
        os.environ.setdefault("WANDB_NAME", str(train_cfg["wandb_run_name"]))
    if train_cfg.get("wandb_log_model") is not None:
        os.environ.setdefault("WANDB_LOG_MODEL", str(train_cfg["wandb_log_model"]).lower())
