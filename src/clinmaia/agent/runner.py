"""CLI runner for ClinMAIA MDT case analysis and longitudinal state updates."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_MAX_MDT_AGENTS = 4


def _load_case_payload(input_path: Path) -> tuple[dict[str, Any], str, str | None, int | None, int | None]:
    payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        if not payload or not isinstance(payload[0], dict):
            raise ValueError(f"Expected at least one JSON object in {input_path}")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported input JSON type in {input_path}: {type(payload).__name__}")

    if "case_data" in payload and isinstance(payload["case_data"], dict):
        return (
            payload["case_data"],
            str(payload.get("user_request") or ""),
            payload.get("case_id"),
            payload.get("max_rounds"),
            payload.get("max_selected_agents"),
        )
    return (
        payload,
        str(payload.get("user_request") or ""),
        payload.get("case_id"),
        None,
        None,
    )


def _shorten(value: Any, *, max_chars: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[:max_chars] + "...[truncated]"


def _build_summary(result: Any, *, input_path: Path, user_request: str) -> dict[str, Any]:
    data = result.model_dump()
    planner_output = data.get("planner_output") or {}
    case_brief = data.get("case_brief") or {}
    final_summary = data.get("final_summary") or {}
    return {
        "run_info": {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "input_path": str(input_path),
            "case_id": data.get("case_id"),
            "user_request": user_request,
        },
        "case_brief": {
            "case_phase": case_brief.get("case_phase"),
            "chief_concern": case_brief.get("chief_concern"),
            "key_signals": case_brief.get("key_signals") or [],
            "available_evidence_types": case_brief.get("available_evidence_types") or [],
            "evidence_index_count": len(case_brief.get("evidence_index") or []),
        },
        "planner": {
            "case_phase": planner_output.get("case_phase"),
            "reasoning_summary": planner_output.get("reasoning_summary"),
            "selected_agents": [
                {
                    "agent_id": item.get("agent_id"),
                    "priority": item.get("priority"),
                    "reason": item.get("reason"),
                    "clinical_questions": item.get("clinical_questions") or [],
                }
                for item in planner_output.get("selected_agents") or []
                if isinstance(item, dict)
            ],
        },
        "mdt_decision": data.get("mdt_decision") or {},
        "final_summary": {
            "answer_to_user_request": _shorten(final_summary.get("answer_to_user_request", ""), max_chars=800),
            "overall_risk_level": final_summary.get("overall_risk_level", "unknown"),
            "requires_human_review": final_summary.get("requires_human_review"),
        },
    }


def _run_dry_preview(case_data: dict[str, Any], *, case_id: str | None, user_request: str) -> dict[str, Any]:
    from .evidence_store import EvidenceProcessor
    from .planner_guardrails import apply_planner_guardrails

    store = EvidenceProcessor()
    brief = store.add_case(case_data, case_id=case_id, user_request=user_request)
    guardrail_result = apply_planner_guardrails(
        case_brief=brief,
        case_data=case_data,
        selected_agents=[],
        user_request=user_request,
    )
    return {
        "mode": "dry_run",
        "case_id": brief.case_id,
        "case_phase": brief.case_phase,
        "available_evidence_types": brief.available_evidence_types,
        "evidence_count": len(brief.evidence_index),
        "guardrail_selected_agents": [
            {
                "agent_id": plan.agent_id,
                "priority": plan.priority,
                "reason": plan.reason,
                "clinical_questions": plan.clinical_questions,
            }
            for plan in guardrail_result.selected_agents
        ],
        "guardrail_additions": [item.model_dump() for item in guardrail_result.additions],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a single ClinMAIA MDT consultation from a JSON case file.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a case JSON payload.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path for compact JSON summary output.")
    parser.add_argument("--raw-output", type=Path, default=None, help="Optional path for full raw MDT result JSON.")
    parser.add_argument(
        "--prior-state", type=Path, default=None, help="Optional prior MdtCaseState JSON for longitudinal update."
    )
    parser.add_argument("--user-request", default=None, help="Override clinical user request.")
    parser.add_argument("--case-id", default=None, help="Override case identifier.")
    parser.add_argument("--max-rounds", type=int, default=None, help="Maximum coordinator consultation rounds.")
    parser.add_argument(
        "--max-selected-agents", type=int, default=None, help=f"Maximum specialties (1..{DEFAULT_MAX_MDT_AGENTS})."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run EvidenceProcessor and deterministic Planner guardrails locally without calling any LLM server.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case_data, file_request, file_case_id, file_rounds, file_agents = _load_case_payload(args.input)
    user_request = args.user_request if args.user_request is not None else file_request
    case_id = args.case_id if args.case_id is not None else file_case_id
    max_rounds = args.max_rounds if args.max_rounds is not None else (file_rounds if file_rounds is not None else 1)

    if args.dry_run:
        preview = _run_dry_preview(case_data, case_id=case_id, user_request=user_request)
        rendered = json.dumps(preview, ensure_ascii=False, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    from .config import MAX_MDT_AGENTS
    from .orchestrator import run_mdt_case_sync, update_mdt_case_sync

    max_selected_agents = (
        args.max_selected_agents
        if args.max_selected_agents is not None
        else (file_agents if file_agents is not None else MAX_MDT_AGENTS)
    )

    if args.prior_state is not None:
        prior_state = json.loads(args.prior_state.read_text(encoding="utf-8-sig"))
        result = update_mdt_case_sync(
            prior_state,
            case_data,
            user_request=user_request,
            case_id=case_id,
            max_rounds=max_rounds,
            max_selected_agents=max_selected_agents,
        )
    else:
        result = run_mdt_case_sync(
            case_data,
            user_request=user_request,
            case_id=case_id,
            max_rounds=max_rounds,
            max_selected_agents=max_selected_agents,
        )

    if args.raw_output is not None:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        args.raw_output.write_text(
            json.dumps(result.model_dump(), ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    summary = _build_summary(result, input_path=args.input, user_request=user_request)
    rendered_summary = json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered_summary + "\n", encoding="utf-8")
    else:
        print(rendered_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
