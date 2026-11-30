"""FastAPI HTTP server for the ClinMAIA HippoRAG Personalized PageRank service."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import threading
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

from .config import load_rag_config
from .llm import rag_llm_telemetry_recorder
from .retrieve import get_rag_instance, retrieve_medical_kg

_STATE: dict[str, Any] = {
    "loaded": False,
    "loading": False,
    "load_started_at": None,
    "load_finished_at": None,
    "load_latency_ms": None,
    "error": "",
}
_LOAD_LOCK: asyncio.Lock | None = None
_RETRIEVE_LOCK = threading.Lock()


def _get_load_lock() -> asyncio.Lock:
    global _LOAD_LOCK
    if _LOAD_LOCK is None:
        _LOAD_LOCK = asyncio.Lock()
    return _LOAD_LOCK


def _retrieve_with_model_telemetry(
    arguments: dict[str, Any],
    model_calls: list[dict[str, Any]],
) -> list[list[str]]:
    # Serialize access to the singleton retriever because query embedding caches are mutable.
    with _RETRIEVE_LOCK, rag_llm_telemetry_recorder(model_calls.append):
        return retrieve_medical_kg(arguments)


async def ensure_loaded() -> None:
    """Lazily initialize the singleton HippoRAG index once."""
    if _STATE["loaded"]:
        return
    async with _get_load_lock():
        if _STATE["loaded"]:
            return
        _STATE.update(
            {
                "loading": True,
                "load_started_at": time.time(),
                "load_finished_at": None,
                "load_latency_ms": None,
                "error": "",
            }
        )
        started = time.perf_counter()
        try:
            await asyncio.to_thread(get_rag_instance)
        except Exception as exc:
            _STATE.update(
                {
                    "loaded": False,
                    "loading": False,
                    "load_finished_at": time.time(),
                    "load_latency_ms": int((time.perf_counter() - started) * 1000),
                    "error": str(exc),
                }
            )
            raise
        _STATE.update(
            {
                "loaded": True,
                "loading": False,
                "load_finished_at": time.time(),
                "load_latency_ms": int((time.perf_counter() - started) * 1000),
                "error": "",
            }
        )


def _import_fastapi_stack() -> tuple[Any, Any, Any, Any]:
    try:
        fastapi_mod = importlib.import_module("fastapi")
        pydantic_mod = importlib.import_module("pydantic")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FastAPI and Pydantic are required to serve clinmaia.rag. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc
    return fastapi_mod.FastAPI, fastapi_mod.HTTPException, pydantic_mod.create_model, pydantic_mod.Field


def create_app(*, preload: bool | None = None) -> Any:
    """Create the FastAPI application exposing ``/rag/health`` and ``/rag/retrieve``."""
    fastapi_cls, http_exception_cls, create_model_fn, field_fn = _import_fastapi_stack()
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

    @app.get("/rag/health")
    async def health() -> dict[str, Any]:
        status = "ok" if _STATE["loaded"] else "loading" if _STATE["loading"] else "not_loaded"
        return {"status": status, **_STATE}

    @app.post("/rag/retrieve")
    async def retrieve(body: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        model_calls: list[dict[str, Any]] = []
        try:
            payload = retrieve_request_model.model_validate(body)
        except Exception as exc:
            raise http_exception_cls(status_code=422, detail=str(exc)) from exc
        queries = [payload.query] if isinstance(payload.query, str) else list(payload.query)
        try:
            await ensure_loaded()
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

    return app


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``clinmaia rag.serve``."""
    cfg = load_rag_config()
    parser = argparse.ArgumentParser(description="Serve the ClinMAIA HippoRAG Personalized PageRank API.")
    parser.add_argument("--host", default=cfg.host, help=f"Bind host (default: {cfg.host}).")
    parser.add_argument("--port", type=int, default=cfg.port, help=f"Bind port (default: {cfg.port}).")
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Defer loading the HippoRAG graph and embedding model until the first /rag/retrieve call.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        uvicorn = importlib.import_module("uvicorn")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Uvicorn is required to run the HippoRAG HTTP service. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc

    app = create_app(preload=not args.no_preload)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
