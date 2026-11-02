"""Source inventory for new protocol builds, independent of clinical metadata."""

from pathlib import Path

PROTOCOL_BUILD_SOURCES = (
    "src/clinmaia/config.py",
    "src/clinmaia/data/builders/general_obstetrics.py",
    "src/clinmaia/data/builders/protocol_review.py",
    "src/clinmaia/data/builders/protocol_information.py",
    "src/clinmaia/data/builders/protocol_recovery.py",
    "src/clinmaia/data/clinical_records.py",
    "src/clinmaia/data/builders/protocol_provenance.py",
    "src/clinmaia/clinical/general_obstetrics.py",
)
PROTOCOL_RESOURCE_SOURCES = (
    "src/clinmaia/clinical/resources/diagnoses.json",
    "src/clinmaia/clinical/resources/tools.json",
    "src/clinmaia/clinical/resources/diagnosis_prompt.txt",
    "src/clinmaia/clinical/resources/tool_selection_prompt.txt",
)


def protocol_build_source_paths(repository_root: Path) -> tuple[Path, ...]:
    """Return the build code and packaged clinical-resource sources."""
    return tuple(repository_root / name for name in PROTOCOL_BUILD_SOURCES + PROTOCOL_RESOURCE_SOURCES)
