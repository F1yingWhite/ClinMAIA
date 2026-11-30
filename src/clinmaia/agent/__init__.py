"""ClinMAIA hierarchical multi-agent MDT orchestration package."""

from __future__ import annotations

from .agents import AGENTS, get_agent, list_agents, route_tool
from .base_agent import MdtDepartmentAgent
from .config import AGENT_CONFIGS, DEFAULT_UNIFIED_INFERENCE_URL
from .evidence_store import EvidenceProcessor
from .orchestrator import (
    run_mdt_case,
    run_mdt_case_sync,
    update_mdt_case,
    update_mdt_case_sync,
)

__all__ = [
    "AGENTS",
    "AGENT_CONFIGS",
    "DEFAULT_UNIFIED_INFERENCE_URL",
    "EvidenceProcessor",
    "MdtDepartmentAgent",
    "get_agent",
    "list_agents",
    "route_tool",
    "run_mdt_case",
    "run_mdt_case_sync",
    "update_mdt_case",
    "update_mdt_case_sync",
]
