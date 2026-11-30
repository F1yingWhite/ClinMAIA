from __future__ import annotations

from typing import Any

from .base_agent import MdtDepartmentAgent
from .config import AGENT_CONFIGS, AGENT_ID_ALIASES, normalize_agent_id

AGENTS: dict[str, MdtDepartmentAgent] = {config.agent_id: MdtDepartmentAgent(config) for config in AGENT_CONFIGS}


def list_agents() -> list[dict[str, Any]]:
    return [agent.public_dict() for agent in AGENTS.values()]


def get_agent(agent_id: str) -> MdtDepartmentAgent:
    agent_id = normalize_agent_id(agent_id)
    try:
        return AGENTS[agent_id]
    except KeyError as exc:
        raise KeyError(f"unknown MDT agent: {agent_id}") from exc


def route_tool(task_or_alias: str) -> MdtDepartmentAgent:
    matched = [agent for agent in AGENTS.values() if agent.can_call(task_or_alias)]
    if not matched:
        raise KeyError(f"no MDT agent can call tool/task: {task_or_alias}")
    if len(matched) > 1:
        names = ", ".join(agent.agent_id for agent in matched)
        raise ValueError(f"tool/task maps to multiple MDT agents: {task_or_alias} -> {names}")
    return matched[0]


def legacy_agent_aliases() -> dict[str, str]:
    return dict(AGENT_ID_ALIASES)


def call_tool(
    task_or_alias: str,
    sample: dict[str, Any],
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    agent = route_tool(task_or_alias)
    return agent.call_tool(task_or_alias, sample, timeout=timeout)
