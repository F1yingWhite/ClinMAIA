from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, cast

import yaml

ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def find_repository_root(
    start: Path | str | None = None,
    markers: tuple[str, ...] = ("pyproject.toml", ".git"),
) -> Path:
    """Discover the project root by walking up from ``start``.

    Priority:
        1. ``CLINMAIA_ROOT`` environment variable.
        2. Nearest directory containing one of ``markers``.
    """
    env_root = os.environ.get("CLINMAIA_ROOT")
    if env_root:
        root = Path(env_root).resolve()
        if root.is_dir():
            return root
        raise FileNotFoundError(f"CLINMAIA_ROOT points to non-existent path: {env_root}")

    start = Path.cwd() if start is None else Path(start).expanduser().resolve()

    current: Path = start if start.is_dir() else start.parent
    for parent in (current, *current.parents):
        if any((parent / marker).exists() for marker in markers):
            return parent

    raise FileNotFoundError(f"Could not find project root from {start}. Set CLINMAIA_ROOT or run from the repo.")


def _expand_match(match: re.Match[str]) -> str:
    key = match.group(1)
    default = match.group(2)
    value = os.environ.get(key)
    if value is None or (value == "" and default is not None):
        value = default
    if value is None:
        raise ValueError(f"Environment variable {key!r} is not set and has no default")
    return value


def expand_env_vars(value: str) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` placeholders in a string."""
    return ENV_VAR_PATTERN.sub(_expand_match, value)


def resolve_path(value: str | Path, root: Path | None = None) -> Path:
    """Resolve a string or Path relative to root, expanding env vars in strings."""
    expanded = expand_env_vars(os.fspath(value))
    path = Path(expanded).expanduser()
    if not path.is_absolute() and root is not None:
        path = root / path
    return path.resolve()


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return value


def load_config(path: Path | str, root: Path | None = None) -> dict[str, Any]:
    """Load a YAML config and expand ``${...}`` placeholders in string values recursively."""
    raw = load_yaml(path)
    return cast(dict[str, Any], _expand_values(raw, root or find_repository_root()))


def _expand_values(value: Any, root: Path) -> Any:
    if isinstance(value, str):
        expanded = expand_env_vars(value)
        # If the expanded string looks like an absolute or root-relative path, resolve it.
        if expanded.startswith("/") and not expanded.startswith("//"):
            return str(resolve_path(expanded, root))
        return expanded
    if isinstance(value, dict):
        return {key: _expand_values(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_values(item, root) for item in value]
    return value
