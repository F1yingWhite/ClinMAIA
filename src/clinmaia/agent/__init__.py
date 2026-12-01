"""ClinMAIA hierarchical multi-agent MDT orchestration package."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AGENTS": (".agents", "AGENTS"),
    "get_agent": (".agents", "get_agent"),
    "list_agents": (".agents", "list_agents"),
    "route_tool": (".agents", "route_tool"),
    "MdtDepartmentAgent": (".base_agent", "MdtDepartmentAgent"),
    "AGENT_CONFIGS": (".config", "AGENT_CONFIGS"),
    "DEFAULT_UNIFIED_INFERENCE_URL": (".config", "DEFAULT_UNIFIED_INFERENCE_URL"),
    "EvidenceProcessor": (".evidence_store", "EvidenceProcessor"),
    "run_mdt_case": (".orchestrator", "run_mdt_case"),
    "run_mdt_case_sync": (".orchestrator", "run_mdt_case_sync"),
    "update_mdt_case": (".orchestrator", "update_mdt_case"),
    "update_mdt_case_sync": (".orchestrator", "update_mdt_case_sync"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
