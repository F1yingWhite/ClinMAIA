from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field

from .evidence_store import GLOBAL_EVIDENCE_STORE
from .schemas import EvidenceQuery, EvidenceRequest


class AddCaseRequest(BaseModel):
    case_id: str | None = Field(default=None)
    user_request: str = ""
    case_data: dict[str, Any] = Field(default_factory=dict)


class UpdateEvidenceRequestStatus(BaseModel):
    status: str
    evidence_refs: list[str] = Field(default_factory=list)


def create_app() -> Any:
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise ImportError(
            "fastapi is required to create the ClinMAIA evidence API app. Install the eval/agent extra."
        ) from exc

    app = FastAPI(title="ClinMAIA Evidence Store API", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/evidence/cases")
    def add_case(payload: AddCaseRequest) -> dict[str, Any]:
        try:
            brief = GLOBAL_EVIDENCE_STORE.add_case(
                payload.case_data,
                case_id=payload.case_id,
                user_request=payload.user_request,
            )
            return {"case_id": brief.case_id, "case_brief": brief.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/evidence/cases/{case_id}/brief")
    def get_brief(case_id: str) -> dict[str, Any]:
        try:
            return GLOBAL_EVIDENCE_STORE.get_brief(case_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evidence/query")
    def query_evidence(payload: EvidenceQuery) -> dict[str, Any]:
        return {
            "case_id": payload.case_id,
            "items": [item.model_dump() for item in GLOBAL_EVIDENCE_STORE.query(payload)],
        }

    @app.get("/evidence/cases/{case_id}/items/{evidence_id}")
    def get_item(case_id: str, evidence_id: str) -> dict[str, Any]:
        try:
            return GLOBAL_EVIDENCE_STORE.get_item(case_id, evidence_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evidence/cases/{case_id}/requests")
    def add_evidence_request(case_id: str, payload: EvidenceRequest) -> dict[str, Any]:
        return GLOBAL_EVIDENCE_STORE.add_evidence_request(case_id, payload).model_dump()

    @app.get("/evidence/cases/{case_id}/requests")
    def list_evidence_requests(case_id: str, status: str | None = None) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "requests": [
                item.model_dump() for item in GLOBAL_EVIDENCE_STORE.list_evidence_requests(case_id, status=status)
            ],
        }

    @app.patch("/evidence/cases/{case_id}/requests/{request_id}")
    def update_evidence_request(
        case_id: str,
        request_id: str,
        payload: UpdateEvidenceRequestStatus,
    ) -> dict[str, Any]:
        try:
            return GLOBAL_EVIDENCE_STORE.update_evidence_request_status(
                case_id,
                request_id,
                payload.status,
                evidence_refs=payload.evidence_refs,
            ).model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


def __getattr__(name: str) -> Any:
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "uvicorn is required to serve the ClinMAIA evidence API. Install the eval/agent extra."
        ) from exc

    uvicorn.run(
        create_app(),
        host=os.environ.get("MDT_EVIDENCE_HOST", "127.0.0.1"),
        port=int(os.environ.get("MDT_EVIDENCE_PORT", "8030")),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
