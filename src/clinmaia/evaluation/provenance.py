"""Source files recorded by new protocol inference runs."""

from pathlib import Path

PROTOCOL_INFERENCE_SOURCES = (
    "src/clinmaia/evaluation/protocol_inference.py",
    "src/clinmaia/evaluation/provenance.py",
    "src/clinmaia/data/general_obstetrics.py",
    "src/clinmaia/clinical/general_obstetrics.py",
)


def protocol_inference_source_paths(repository_root: Path | None = None) -> tuple[Path, ...]:
    """Return the actual inference implementation and its protocol dependencies."""
    if repository_root is not None:
        return tuple(repository_root / name for name in PROTOCOL_INFERENCE_SOURCES)
    package_root = Path(__file__).resolve().parents[1]
    return tuple(package_root / name.removeprefix("src/clinmaia/") for name in PROTOCOL_INFERENCE_SOURCES)
