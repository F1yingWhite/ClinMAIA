from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinmaia.config import load_yaml
from clinmaia.data.training_manifest import (
    TrainingManifestError,
    VerifiedTrainingManifest,
    verify_training_manifest,
)


class TrainingDataError(ValueError):
    """Raised when a training config does not select one verified READY dataset."""


@dataclass(frozen=True)
class VerifiedTrainingConfig:
    config_path: Path
    train_file: Path
    dataset: VerifiedTrainingManifest
    effective_do_eval: bool


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainingDataError(f"{field} must be a mapping")
    return value


def verify_training_config(
    config_path: Path,
    *,
    no_eval: bool = False,
    training_root: Path | None = None,
) -> VerifiedTrainingConfig:
    """Verify a config's sole JSONL training input before distributed launch."""
    if training_root is None:
        configured_root = os.environ.get("CLINMAIA_TRAINING_ROOT")
        if not configured_root:
            raise TrainingDataError(
                "Supply --training-root or set CLINMAIA_TRAINING_ROOT to the reviewed training root"
            )
        training_root = Path(configured_root)
    config_path = config_path.expanduser().resolve(strict=True)
    config = _require_mapping(load_yaml(config_path), field="config")
    data = _require_mapping(config.get("data"), field="data")
    training = _require_mapping(config.get("training"), field="training")

    for shard_field in ("train_shards", "eval_shards"):
        if shard_field in data:
            raise TrainingDataError(
                f"data.{shard_field} is not allowed; reviewed launches must use one READY train.jsonl authority"
            )

    raw_train_file = data.get("train_file")
    if not isinstance(raw_train_file, str) or not raw_train_file.strip():
        raise TrainingDataError("data.train_file must be one non-empty absolute path string")
    train_file = Path(raw_train_file).expanduser()
    if not train_file.is_absolute():
        raise TrainingDataError("data.train_file must be an absolute path")
    if train_file.name != "train.jsonl":
        raise TrainingDataError("data.train_file must name train.jsonl exactly")

    normalized_train_file = Path(os.path.abspath(os.fspath(train_file)))
    try:
        resolved_train_file = train_file.resolve(strict=True)
    except OSError as exc:
        raise TrainingDataError(f"data.train_file is not readable: {train_file}") from exc
    if train_file != normalized_train_file or train_file != resolved_train_file:
        raise TrainingDataError("data.train_file must be a canonical path without '..' or symlink aliases")

    try:
        resolved_training_root = training_root.resolve(strict=True)
        resolved_train_file.relative_to(resolved_training_root)
    except (OSError, ValueError) as exc:
        raise TrainingDataError(f"data.train_file must be under the training root {training_root}") from exc

    manifest_root = resolved_train_file.parent
    try:
        dataset = verify_training_manifest(manifest_root, require_ready=True)
    except (TrainingManifestError, OSError, json.JSONDecodeError) as exc:
        raise TrainingDataError(f"READY training authority verification failed: {exc}") from exc
    if dataset.root != manifest_root or resolved_train_file != dataset.root / "train.jsonl":
        raise TrainingDataError("data.train_file does not match the verified authority's train.jsonl")

    effective_do_eval = bool(training.get("do_eval", True)) and not no_eval
    if effective_do_eval:
        raise TrainingDataError(
            "evaluation is enabled, but no READY evaluation authority is currently approved; "
            "set training.do_eval=false or launch with NO_EVAL=1"
        )

    return VerifiedTrainingConfig(
        config_path=config_path,
        train_file=resolved_train_file,
        dataset=dataset,
        effective_do_eval=effective_do_eval,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify a reviewed READY training manifest before launch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Apply the same evaluation override that the training launch will receive.",
    )
    parser.add_argument(
        "--training-root",
        type=Path,
        help="Require training inputs under this root; defaults to CLINMAIA_TRAINING_ROOT.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        verified = verify_training_config(args.config, no_eval=args.no_eval, training_root=args.training_root)
    except (TrainingDataError, FileNotFoundError) as exc:
        raise SystemExit(f"Training data authority preflight failed: {exc}") from exc
    print(
        json.dumps(
            {
                "status": "VERIFIED_READY_TRAINING_AUTHORITY",
                "config_path": verified.config_path.as_posix(),
                "train_file": verified.train_file.as_posix(),
                "train_rows": verified.dataset.train_rows,
                "train_bytes": verified.dataset.train_bytes,
                "train_sha256": verified.dataset.train_sha256,
                "manifest_sha256": verified.dataset.manifest["manifest_sha256"],
                "effective_do_eval": verified.effective_do_eval,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
