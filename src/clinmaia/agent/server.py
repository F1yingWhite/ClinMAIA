import argparse
import asyncio
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

from .evidence_api import validate_bind_security

DEFAULT_DEPARTMENT_QUESTIONS = {
    "maternal_medicine": "Assess maternal clinical risks, diagnoses, management recommendations, and missing evidence.",
    "fetal_medicine": "Assess fetal imaging, genetics, growth, placental risks, recommendations, and missing evidence.",
    "general_obstetrics": "Assess obstetric, labor, delivery timing, intrapartum risks, recommendations, and missing evidence.",
    "neonatology": "Assess neonatal transition, resuscitation, early complication risks, recommendations, and missing evidence.",
}


def _file_fingerprint(path: str) -> dict[str, Any]:
    file_path = Path(path)
    try:
        content = file_path.read_bytes()
        stat = file_path.stat()
    except OSError as exc:
        return {"path": str(file_path), "error": str(exc)}
    return {
        "path": str(file_path),
        "mtime": stat.st_mtime,
        "sha256_12": hashlib.sha256(content).hexdigest()[:12],
    }


def _service_debug() -> dict[str, Any]:
    from . import evidence_store, tool_argument_mapper

    return {
        "server": _file_fingerprint(__file__),
        "evidence_store": _file_fingerprint(evidence_store.__file__ or ""),
        "tool_argument_mapper": _file_fingerprint(tool_argument_mapper.__file__ or ""),
    }


def _journal_path(payload_dict: dict[str, Any], case_id: str | None) -> tuple[Path | None, str]:
    fingerprint = hashlib.sha256(
        json.dumps(payload_dict, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    directory = os.environ.get("CLINMAIA_RESULT_JOURNAL_DIR") or os.environ.get("MDT_RESULT_JOURNAL_DIR")
    raw_prefixes = os.environ.get("CLINMAIA_JOURNAL_CASE_PREFIXES") or os.environ.get("MDT_JOURNAL_CASE_PREFIXES", "")
    prefixes = tuple(item.strip() for item in raw_prefixes.split(",") if item.strip())
    if not directory:
        return None, fingerprint
    if prefixes and not (case_id or "").startswith(prefixes):
        return None, fingerprint
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(root, 0o700)
    return root / f"{fingerprint}.json", fingerprint


def _save_journal(path: Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    temporary = path.with_suffix(".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, default=str)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(path)


def create_app() -> Any:
    try:
        from fastapi import Depends, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "fastapi and pydantic are required to create the ClinMAIA MDT API app. Install the agent extra."
        ) from exc

    from .agents import AGENTS, get_agent
    from .config import MAX_MDT_AGENTS
    from .evidence_api import create_app as create_evidence_app
    from .evidence_store import EvidenceProcessor
    from .llm_utils import JSON_STAGE_AUDIT
    from .mdt_decision import mark_mdt_decision_for_review
    from .orchestrator import run_mdt_case, update_mdt_case
    from .quality_gate import evaluate_output_quality

    class MdtRunRequest(BaseModel):
        case_id: str | None = None
        user_request: str = ""
        case_data: dict[str, Any] = Field(default_factory=dict)
        max_rounds: int = Field(default=2, ge=0, le=5)
        max_selected_agents: int = Field(default=MAX_MDT_AGENTS, ge=1, le=MAX_MDT_AGENTS)

    class MdtUpdateRequest(BaseModel):
        prior_state: dict[str, Any] = Field(default_factory=dict)
        delta_evidence: dict[str, Any] = Field(default_factory=dict)
        prior_case_data: dict[str, Any] | None = None
        user_request: str = ""
        case_id: str | None = None
        max_rounds: int = Field(default=2, ge=0, le=5)
        max_selected_agents: int = Field(default=MAX_MDT_AGENTS, ge=1, le=MAX_MDT_AGENTS)

    class DepartmentRunRequest(BaseModel):
        case_id: str | None = None
        case_data: dict[str, Any] = Field(min_length=1)
        prompt: str | None = Field(default=None, max_length=4000)

    app = create_evidence_app()
    app.title = "ClinMAIA MDT Agents API"
    require_agent_auth = app.state.require_agent_auth
    auth_deps = [Depends(require_agent_auth)]

    @app.get("/agents", dependencies=auth_deps)
    async def available_agents() -> dict[str, Any]:
        return {
            "agents": [
                {"agent_id": agent.agent_id, "department_name": agent.department_name} for agent in AGENTS.values()
            ]
        }

    @app.post("/agents/{agent_id}/run", dependencies=auth_deps)
    async def run_department(agent_id: str, payload: DepartmentRunRequest) -> dict[str, Any]:
        if agent_id not in AGENTS:
            raise HTTPException(status_code=404, detail="unknown department agent")
        question = (payload.prompt or "").strip() or DEFAULT_DEPARTMENT_QUESTIONS[agent_id]
        store = EvidenceProcessor()
        brief = store.add_case(payload.case_data, case_id=payload.case_id, user_request=question)
        try:
            output = await asyncio.wait_for(
                get_agent(agent_id).run(
                    case_brief=brief,
                    clinical_questions=[question],
                    evidence_loader=store,
                ),
                timeout=float(os.environ.get("MDT_AGENT_TIMEOUT_SECONDS", "600")),
            )
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="department execution timed out") from exc
        return {
            "case_id": brief.case_id,
            "agent_id": agent_id,
            "status": "partial" if any(item.status == "failed" for item in output.tool_results) else "completed",
            "mdt_review_performed": False,
            "department_output": output.model_dump(),
        }

    @app.get("/predictions/tasks", dependencies=auth_deps)
    async def prediction_catalog() -> dict[str, Any]:
        from .prediction_tools import specs

        return {
            "tasks": [
                {
                    k: spec[k]
                    for k in (
                        "task_id",
                        "name",
                        "specialty_id",
                        "tool_name",
                        "input_fields",
                        "output_schema",
                        "prompt_version",
                    )
                }
                for spec in specs().values()
            ]
        }

    @app.post("/predictions/{task_id}", dependencies=auth_deps)
    async def prediction(task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from .prediction_tools import predict

        try:
            result = await predict(task_id, payload, payload.get("requested_by_agent", ""))
            return dict(result.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/mdt/run", dependencies=auth_deps)
    async def run_mdt(payload: MdtRunRequest) -> dict[str, Any]:
        journal_path, fingerprint = _journal_path(payload.model_dump(), payload.case_id)
        version = os.environ.get("MDT_RUN_VERSION", "unversioned")
        if journal_path and journal_path.exists():
            previous = json.loads(journal_path.read_text(encoding="utf-8"))
            if previous.get("deployment_version") != version:
                raise HTTPException(
                    status_code=409, detail="Batch request already belongs to another deployment version"
                )
            if previous.get("status") == "completed":
                return dict(previous["response"])
            if previous.get("status") == "failed":
                raise HTTPException(status_code=previous.get("http_status", 500), detail=previous.get("error"))
            raise HTTPException(status_code=409, detail="Batch request is already in flight; inspect its journal")
        journal: dict[str, Any] = {
            "case_id": payload.case_id,
            "request_sha256": fingerprint,
            "deployment_version": version,
            "server_pid": os.getpid(),
            "started_at": time.time(),
            "status": "running",
        }
        _save_journal(journal_path, journal)
        case_timeout = float(os.environ.get("MDT_CASE_TIMEOUT_SECONDS", "2400"))
        stage_audit: list[dict[str, Any]] = []
        audit_token = JSON_STAGE_AUDIT.set(stage_audit)
        try:
            result = await asyncio.wait_for(
                run_mdt_case(
                    payload.case_data,
                    user_request=payload.user_request,
                    case_id=payload.case_id,
                    max_rounds=payload.max_rounds,
                    max_selected_agents=payload.max_selected_agents,
                ),
                timeout=case_timeout,
            )
            response = dict(result.model_dump())
            response["_service_debug"] = _service_debug()
            response.setdefault("state_snapshot", {}).setdefault("debug", {})["json_stage_audit"] = stage_audit
            quality = evaluate_output_quality(payload.case_data, response)
            response["quality_validation"] = quality
            if quality["requires_review"]:
                response["final_summary"]["requires_human_review"] = True
                response["final_summary"]["quality_review_reasons"] = quality["issues"]
                review = response["state_snapshot"].setdefault("human_review", {})
                review.update(requires_human_review=True, status="required")
                if review.get("review_level") in {None, "none"}:
                    review["review_level"] = "routine"
                review.setdefault("trigger_types", []).append("output_quality")
                review.setdefault("review_reasons", []).append(
                    "Output parsing or evidence support requires clinician review."
                )
                response["final_summary"]["human_review"] = review
                response["state_snapshot"].setdefault("final_summary", {})["requires_human_review"] = True
                response["state_snapshot"]["final_summary"]["raw_summary"] = response["final_summary"]
                mark_mdt_decision_for_review(response, "output_quality_requires_review")
            _save_journal(
                journal_path,
                {
                    **journal,
                    "status": "completed",
                    "completed_at": time.time(),
                    "http_status": 200,
                    "response": response,
                },
            )
            return response
        except Exception as exc:
            error_message = (
                f"case execution exceeded {case_timeout:g}-second deadline"
                if isinstance(exc, TimeoutError)
                else str(exc)
            )
            error_status = 504 if isinstance(exc, TimeoutError) else 500
            _save_journal(
                journal_path,
                {
                    **journal,
                    "status": "failed",
                    "completed_at": time.time(),
                    "http_status": error_status,
                    "error": error_message,
                    "error_type": type(exc).__name__,
                    "traceback": traceback.format_exc(),
                    "json_stage_audit": stage_audit,
                    "failed_context_payload": getattr(exc, "context_payload", None),
                    "context_omissions": getattr(exc, "context_omissions", None),
                },
            )
            raise HTTPException(status_code=error_status, detail=error_message) from exc
        finally:
            JSON_STAGE_AUDIT.reset(audit_token)

    @app.post("/mdt/update", dependencies=auth_deps)
    async def update_mdt(payload: MdtUpdateRequest) -> dict[str, Any]:
        case_timeout = float(os.environ.get("MDT_CASE_TIMEOUT_SECONDS", "2400"))
        try:
            result = await asyncio.wait_for(
                update_mdt_case(
                    payload.prior_state,
                    payload.delta_evidence,
                    user_request=payload.user_request,
                    prior_case_data=payload.prior_case_data,
                    case_id=payload.case_id,
                    max_rounds=payload.max_rounds,
                    max_selected_agents=payload.max_selected_agents,
                ),
                timeout=case_timeout,
            )
            return dict(result.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"longitudinal case update exceeded {case_timeout:g}-second deadline",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def __getattr__(name: str) -> Any:
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the ClinMAIA MDT multi-agent FastAPI service.")
    parser.add_argument("--host", default=os.environ.get("MDT_AGENTS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MDT_AGENTS_PORT", "8050")))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_bind_security(args.host)
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError("uvicorn is required to serve the ClinMAIA MDT API. Install the agent extra.") from exc

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
