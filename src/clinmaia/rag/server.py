"""FastAPI HTTP server for the ClinMAIA HippoRAG Personalized PageRank service."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import importlib
import ipaddress
import os
import threading
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager, suppress
from typing import Any

from .config import load_rag_config

_STATE: dict[str, Any] = {
    "loaded": False,
    "loading": False,
    "ready": False,
    "node_count": 0,
    "edge_count": 0,
    "target_count": 0,
    "readiness_error": "",
    "load_started_at": None,
    "load_finished_at": None,
    "load_latency_ms": None,
    "error": "",
}
_GRAPH_PATH: str = ""
_GRAPH_SIGNATURE: tuple[int, int] | None = None
_LOAD_LOCK: asyncio.Lock | None = None
_RETRIEVE_LOCK = threading.Lock()


def is_loopback_host(host: str) -> bool:
    """Return True when ``host`` resolves statically to a loopback address."""
    cleaned = host.strip().lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def configured_rag_api_key() -> str:
    """Return the configured RAG API key (falling back to ``CLINMAIA_AGENT_API_KEY``)."""
    for env_name in ("CLINMAIA_RAG_API_KEY", "CLINMAIA_AGENT_API_KEY"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return ""


def verify_rag_request_auth(
    request: Any,
    http_exception_cls: Any,
    *,
    api_key_override: str | None = None,
) -> None:
    """Enforce Bearer or ``X-API-Key`` authentication when a RAG API key is configured."""
    expected = api_key_override.strip() if api_key_override is not None else configured_rag_api_key()
    if not expected:
        return

    provided = ""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    if not provided:
        provided = request.headers.get("x-api-key", "").strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise http_exception_cls(
            status_code=401,
            detail="Unauthorized: valid Bearer token or X-API-Key header required.",
        )


def _get_load_lock() -> asyncio.Lock:
    global _LOAD_LOCK
    if _LOAD_LOCK is None:
        _LOAD_LOCK = asyncio.Lock()
    return _LOAD_LOCK


def _retrieve_with_model_telemetry(
    arguments: dict[str, Any],
    model_calls: list[dict[str, Any]],
) -> list[list[str]]:
    from .llm import rag_llm_telemetry_recorder
    from .retrieve import retrieve_medical_kg

    # Serialize access to the singleton retriever because query embedding caches are mutable.
    with _RETRIEVE_LOCK, rag_llm_telemetry_recorder(model_calls.append):
        return retrieve_medical_kg(arguments)


def _evaluate_index_readiness(rag: Any) -> dict[str, Any]:
    stats = rag.index_stats() if hasattr(rag, "index_stats") else {}
    node_count = int(stats.get("node_count", 0))
    edge_count = int(stats.get("edge_count", 0))
    target_count = int(stats.get("target_count", 0))
    ready = node_count > 0 and target_count > 0
    readiness_error = (
        ""
        if ready
        else (
            f"RAG index is empty (nodes={node_count}, edges={edge_count}, targets={target_count}). "
            "Build an index with 'clinmaia rag.index' or point CLINMAIA_RAG_SAVE_DIR to a populated cache."
        )
    )
    return {
        "ready": ready,
        "node_count": node_count,
        "edge_count": edge_count,
        "target_count": target_count,
        "readiness_error": readiness_error,
    }


def _graph_file_signature(graph_path: str | None) -> tuple[int, int] | None:
    if not graph_path:
        return None
    try:
        st = os.stat(graph_path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _has_newer_graph() -> bool:
    if not _GRAPH_PATH:
        return False
    current_sig = _graph_file_signature(_GRAPH_PATH)
    return current_sig is not None and current_sig != _GRAPH_SIGNATURE


def _load_or_reload_rag_instance(*, reset_cache: bool) -> tuple[dict[str, Any], str, tuple[int, int] | None]:
    from .retrieve import clear_rag_instance_cache, get_rag_instance

    with _RETRIEVE_LOCK:
        if reset_cache:
            clear_rag_instance_cache()
        rag = get_rag_instance()
        readiness = _evaluate_index_readiness(rag)
        raw_graph_path = getattr(rag, "_graph_pickle_filename", None)
        graph_path = str(raw_graph_path) if raw_graph_path else ""
        graph_signature = _graph_file_signature(graph_path)
        if not readiness["ready"]:
            # Do not pin an empty index instance in memory; allow subsequent calls to
            # discover and load a newly built graph cache without restarting the server.
            clear_rag_instance_cache()
        return readiness, graph_path, graph_signature


async def ensure_loaded(*, force_reload: bool = False) -> None:
    """Lazily initialize (or reload when empty or updated on disk) the singleton HippoRAG index."""
    global _GRAPH_PATH, _GRAPH_SIGNATURE
    if not force_reload and _STATE["loaded"] and _STATE["ready"] and not _has_newer_graph():
        return
    async with _get_load_lock():
        needs_reload = force_reload or not (_STATE["loaded"] and _STATE["ready"]) or _has_newer_graph()
        if not needs_reload:
            return

        reset_cache = force_reload or not _STATE["ready"] or _has_newer_graph()
        _STATE.update(
            {
                "loading": True,
                "ready": False,
                "readiness_error": "",
                "load_started_at": time.time(),
                "load_finished_at": None,
                "load_latency_ms": None,
                "error": "",
            }
        )
        started = time.perf_counter()
        try:
            readiness, graph_path, graph_signature = await asyncio.to_thread(
                _load_or_reload_rag_instance,
                reset_cache=reset_cache,
            )
        except Exception as exc:
            _STATE.update(
                {
                    "loaded": False,
                    "loading": False,
                    "ready": False,
                    "readiness_error": str(exc),
                    "load_finished_at": time.time(),
                    "load_latency_ms": int((time.perf_counter() - started) * 1000),
                    "error": str(exc),
                }
            )
            raise
        _GRAPH_PATH = graph_path
        _GRAPH_SIGNATURE = graph_signature
        _STATE.update(
            {
                "loaded": bool(readiness["ready"]),
                "loading": False,
                "load_finished_at": time.time(),
                "load_latency_ms": int((time.perf_counter() - started) * 1000),
                "error": "",
                **readiness,
            }
        )


def _import_fastapi_stack() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        fastapi_mod = importlib.import_module("fastapi")
        pydantic_mod = importlib.import_module("pydantic")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FastAPI and Pydantic are required to serve clinmaia.rag. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc
    return (
        fastapi_mod.FastAPI,
        fastapi_mod.Body,
        fastapi_mod.HTTPException,
        fastapi_mod.Request,
        pydantic_mod.create_model,
        pydantic_mod.Field,
    )


def health_payload() -> dict[str, Any]:
    """Build the current ``/rag/health`` response payload."""
    if _STATE["loading"]:
        status = "loading"
    elif _STATE["loaded"] and _STATE["ready"]:
        status = "ok"
    elif _STATE["load_finished_at"] is not None or _STATE["readiness_error"]:
        status = "not_ready"
    else:
        status = "not_loaded"
    return {"status": status, **_STATE}


def create_app(*, preload: bool | None = None, api_key: str | None = None) -> Any:
    """Create the FastAPI application exposing ``/rag/health`` and ``/rag/retrieve``."""
    fastapi_cls, body_fn, http_exception_cls, request_cls, create_model_fn, field_fn = _import_fastapi_stack()
    cfg = load_rag_config()
    should_preload = cfg.preload if preload is None else preload

    retrieve_request_model = create_model_fn(
        "RagRetrieveRequest",
        query=(str | list[str], ...),
        num_to_retrieve=(int | None, field_fn(default=None, ge=1, le=50)),
    )

    @asynccontextmanager
    async def lifespan(_app: Any) -> Any:
        if should_preload:
            asyncio.create_task(ensure_loaded())
        yield

    app = fastapi_cls(
        title="ClinMAIA HippoRAG Medical KG Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    required_body = body_fn(...)

    async def health() -> dict[str, Any]:
        should_refresh = _has_newer_graph() or (
            not _STATE["ready"] and (should_preload or _STATE["load_finished_at"] is not None)
        )
        if not _STATE["loading"] and should_refresh:
            with suppress(Exception):
                await ensure_loaded()
        return health_payload()

    async def retrieve(request: Any, body: dict[str, Any] = required_body) -> dict[str, Any]:
        verify_rag_request_auth(request, http_exception_cls, api_key_override=api_key)
        started = time.perf_counter()
        model_calls: list[dict[str, Any]] = []
        try:
            payload = retrieve_request_model.model_validate(body)
        except Exception as exc:
            raise http_exception_cls(status_code=422, detail=str(exc)) from exc
        queries = [payload.query] if isinstance(payload.query, str) else list(payload.query)
        try:
            await ensure_loaded()
            if not _STATE["ready"]:
                return {
                    "ok": False,
                    "queries": queries,
                    "docs_per_query": [],
                    "model_calls": model_calls,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "error": str(_STATE["readiness_error"] or "RAG index is empty."),
                }
            arguments: dict[str, Any] = {"query": payload.query}
            if payload.num_to_retrieve is not None:
                arguments["num_to_retrieve"] = payload.num_to_retrieve
            docs_per_query = await asyncio.to_thread(
                _retrieve_with_model_telemetry,
                arguments,
                model_calls,
            )
            return {
                "ok": True,
                "queries": queries,
                "docs_per_query": docs_per_query,
                "model_calls": model_calls,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "queries": queries,
                "docs_per_query": [],
                "model_calls": model_calls,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "error": str(exc),
            }

    health.__annotations__ = {"return": dict[str, Any]}
    retrieve.__annotations__ = {"request": request_cls, "body": dict[str, Any], "return": dict[str, Any]}

    app.add_api_route("/rag/health", health, methods=["GET"])
    app.add_api_route("/rag/retrieve", retrieve, methods=["POST"])

    return app


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``clinmaia rag.serve``."""
    cfg = load_rag_config()
    parser = argparse.ArgumentParser(description="Serve the ClinMAIA HippoRAG Personalized PageRank API.")
    parser.add_argument("--host", default=cfg.host, help=f"Bind host (default: {cfg.host}).")
    parser.add_argument("--port", type=int, default=cfg.port, help=f"Bind port (default: {cfg.port}).")
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override CLINMAIA_RAG_PRELOAD to preload (--preload) or defer (--no-preload) index loading.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    api_key = configured_rag_api_key()
    if not is_loopback_host(args.host) and not api_key:
        raise SystemExit(
            f"Refusing to bind non-loopback host {args.host!r} without "
            "CLINMAIA_RAG_API_KEY (or CLINMAIA_AGENT_API_KEY) configured."
        )

    try:
        uvicorn = importlib.import_module("uvicorn")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Uvicorn is required to run the HippoRAG HTTP service. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc

    app = create_app(preload=args.preload, api_key=api_key or None)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
