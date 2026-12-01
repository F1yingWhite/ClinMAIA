import hmac
import os
from typing import Any

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def configured_api_key() -> str:
    return os.environ.get("CLINMAIA_AGENT_API_KEY", "").strip()


def configured_admin_key() -> str:
    return os.environ.get("CLINMAIA_AGENT_ADMIN_KEY", "").strip()


def validate_bind_security(host: str) -> None:
    if host.strip().lower() not in LOOPBACK_HOSTS and not (configured_api_key() or configured_admin_key()):
        raise RuntimeError(
            f"Refusing to bind ClinMAIA agent service to non-loopback host {host!r} "
            "without CLINMAIA_AGENT_API_KEY or CLINMAIA_AGENT_ADMIN_KEY configured."
        )


def extract_api_key(authorization: str | None, x_api_key: str | None) -> str:
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return ""


def is_admin_authorized(authorization: str | None, x_api_key: str | None) -> bool:
    """Only an explicit CLINMAIA_AGENT_ADMIN_KEY grants cross-case administrative access."""
    expected = configured_admin_key()
    if not expected:
        return False
    provided = extract_api_key(authorization, x_api_key)
    return bool(provided) and hmac.compare_digest(provided, expected)


def is_service_authorized(authorization: str | None, x_api_key: str | None) -> bool:
    """Service-level key grants API access (case creation, MDT runs), NOT cross-case evidence reads."""
    if is_admin_authorized(authorization, x_api_key):
        return True
    expected = configured_api_key()
    if not expected:
        return False
    provided = extract_api_key(authorization, x_api_key)
    return bool(provided) and hmac.compare_digest(provided, expected)


def create_app() -> Any:
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "fastapi and pydantic are required to create the ClinMAIA evidence API app. Install the agent extra."
        ) from exc

    from .evidence_store import GLOBAL_EVIDENCE_STORE, CaseAccessDeniedError
    from .schemas import EvidenceQuery, EvidenceRequest

    class AddCaseRequest(BaseModel):
        case_id: str | None = Field(default=None)
        user_request: str = ""
        case_data: dict[str, Any] = Field(default_factory=dict)

    class UpdateEvidenceRequestStatus(BaseModel):
        status: str
        evidence_refs: list[str] = Field(default_factory=list)

    def require_agent_auth(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if not (configured_api_key() or configured_admin_key()):
            return
        if not is_service_authorized(authorization, x_api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key (provide Authorization: Bearer <key> or X-API-Key).",
            )

    def _raise_case_denied(
        authorization: str | None,
        x_api_key: str | None,
        x_case_token: str | None,
        exc: Exception,
    ) -> None:
        if (
            (configured_api_key() or configured_admin_key())
            and not is_service_authorized(authorization, x_api_key)
            and not x_case_token
        ):
            raise HTTPException(
                status_code=401,
                detail="Authentication required: provide a valid X-Case-Token or admin CLINMAIA_AGENT_ADMIN_KEY.",
            ) from exc
        raise HTTPException(
            status_code=403,
            detail="Case access denied: provide a valid X-Case-Token header or admin CLINMAIA_AGENT_ADMIN_KEY.",
        ) from exc

    app = FastAPI(title="ClinMAIA Evidence Store API", version="1.0.0")
    app.state.require_agent_auth = require_agent_auth

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/evidence/cases", dependencies=[Depends(require_agent_auth)])
    def add_case(
        payload: AddCaseRequest,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        requested_id = str(payload.case_id).strip() if payload.case_id and str(payload.case_id).strip() else None
        try:
            brief, token = GLOBAL_EVIDENCE_STORE.authorize_and_create_or_replace_case(
                payload.case_data,
                case_id=requested_id,
                user_request=payload.user_request,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return {
                "case_id": brief.case_id,
                "case_access_token": token,
                "case_brief": brief.model_dump(),
            }
        except CaseAccessDeniedError as exc:
            raise HTTPException(
                status_code=403,
                detail="Cannot overwrite an existing case without valid X-Case-Token or admin API key.",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/evidence/cases/{case_id}/brief")
    def get_brief(
        case_id: str,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            brief = GLOBAL_EVIDENCE_STORE.authorize_and_get_brief(
                case_id,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return brief.model_dump()
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evidence/query")
    def query_evidence(
        payload: EvidenceQuery,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            items = GLOBAL_EVIDENCE_STORE.authorize_and_query(
                payload,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return {
                "case_id": payload.case_id,
                "items": [item.model_dump() for item in items],
            }
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise

    @app.get("/evidence/cases/{case_id}/items/{evidence_id}")
    def get_item(
        case_id: str,
        evidence_id: str,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            item = GLOBAL_EVIDENCE_STORE.authorize_and_get_item(
                case_id,
                evidence_id,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return item.model_dump()
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/evidence/cases/{case_id}/requests")
    def add_evidence_request(
        case_id: str,
        payload: EvidenceRequest,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            req = GLOBAL_EVIDENCE_STORE.authorize_and_add_request(
                case_id,
                payload,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return req.model_dump()
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise

    @app.get("/evidence/cases/{case_id}/requests")
    def list_evidence_requests(
        case_id: str,
        status: str | None = None,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            reqs = GLOBAL_EVIDENCE_STORE.authorize_and_list_requests(
                case_id,
                status=status,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return {
                "case_id": case_id,
                "requests": [item.model_dump() for item in reqs],
            }
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise

    @app.patch("/evidence/cases/{case_id}/requests/{request_id}")
    def update_evidence_request(
        case_id: str,
        request_id: str,
        payload: UpdateEvidenceRequestStatus,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_case_token: str | None = Header(default=None, alias="X-Case-Token"),
    ) -> dict[str, Any]:
        try:
            req = GLOBAL_EVIDENCE_STORE.authorize_and_update_request(
                case_id,
                request_id,
                payload.status,
                evidence_refs=payload.evidence_refs,
                case_token=x_case_token,
                is_admin=is_admin_authorized(authorization, x_api_key),
            )
            return req.model_dump()
        except CaseAccessDeniedError as exc:
            _raise_case_denied(authorization, x_api_key, x_case_token, exc)
            raise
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
    host = os.environ.get("MDT_EVIDENCE_HOST", "127.0.0.1")
    port = int(os.environ.get("MDT_EVIDENCE_PORT", "8030"))
    validate_bind_security(host)
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "uvicorn is required to serve the ClinMAIA evidence API. Install the agent extra."
        ) from exc

    uvicorn.run(create_app(), host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
