"""Source files recorded by new protocol inference runs."""

from pathlib import Path

PROTOCOL_INFERENCE_SOURCES = (
    "src/clinmaia/evaluation/protocol_inference.py",
    "src/clinmaia/evaluation/provenance.py",
    "src/clinmaia/data/general_obstetrics.py",
    "src/clinmaia/clinical/general_obstetrics.py",
)


def protocol_inference_source_paths(repository_root: Path) -> tuple[Path, ...]:
    """Return the actual inference implementation and its protocol dependencies."""
    return tuple(repository_root / name for name in PROTOCOL_INFERENCE_SOURCES)
