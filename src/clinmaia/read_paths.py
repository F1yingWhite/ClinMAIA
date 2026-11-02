"""Map immutable source paths onto a configured read mount."""

from __future__ import annotations

import os
from pathlib import Path


def rewrite_read_path(path: str | os.PathLike[str]) -> str:
    value = os.fspath(path)
    source = os.environ.get("CLINMAIA_READ_PATH_FROM", "")
    target = os.environ.get("CLINMAIA_READ_PATH_TO", "")
    if bool(source) != bool(target):
        raise ValueError("Set CLINMAIA_READ_PATH_FROM and CLINMAIA_READ_PATH_TO together")
    if not source:
        return value
    source_path, target_path = Path(source), Path(target)
    if not source_path.is_absolute() or not target_path.is_absolute():
        raise ValueError("Read-path remapping requires absolute source and target directories")
    try:
        suffix = Path(value).relative_to(source_path)
    except ValueError:
        return value
    if ".." in suffix.parts:
        raise ValueError("Read-path remapping does not accept parent traversal")
    return str(target_path / suffix)
