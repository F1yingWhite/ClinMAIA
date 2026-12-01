"""ClinMAIA Unified Modality Inference Service (FastAPI, default loopback 127.0.0.1:8020).

Routes prediction requests across all four shared modality backends:
- Imaging / CV (``clinmaia.inference.cv``)
- Genetics (``clinmaia.inference.genetics``)
- Clinical Text (``clinmaia.inference.text``)
- Time-Series & CTG (``clinmaia.inference.timeseries``)
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import ipaddress
import os
import threading
from collections.abc import Sequence
from importlib import import_module
from typing import Any

from .device_config import configure_inference_environment

CV_SOURCE = "cv_tools_service"
TEXT_SOURCE = "text_tools_service"
TIME_SERIES_SOURCE = "time_series_service"
GENETIC_SOURCE = "genetic_tools_service"

CV_KNOWN_ALIASES = {
    "estimate_food_nutrition_from_image",
    "food_nutrition",
    "classify_fetal_ultrasound_image",
    "fetal_ultrasound",
    "localize_fetal_region_ellipse",
    "fetal_ellipse",
    "fetal_segmentation",
    "analyze_placenta_mri_phenotype",
    "placenta_mri",
    "classify_fetal_ultrasound_plane",
    "fetal_plane",
    "measure_fetal_head_circumference",
    "head_circumference",
    "classify_cervical_image_type",
    "cervical_type",
    "predict_fundus_multilabel_conditions",
    "fundus_conditions",
    "generate_ultrasound_report",
    "ultrasound_report",
    "amniotic_fluid_volume",
    "umbilical_cord_abnormality",
    "postpartum_hemorrhage_risk",
    "classify_chest_xray_image",
    "chest_xray",
    "M2-01",
    "M2-02",
    "M2-03",
    "M2-04",
    "M2-05",
    "M3-01",
    "M4-06",
    "M5-07",
}

TIME_SERIES_KNOWN_ALIASES = {f"time_series_task{index}" for index in range(1, 12)}

TEXT_KNOWN_ALIASES = {
    "task17_1_delivery_outcome_classification",
    "task17_1",
    "task17",
    "delivery_outcome",
    "task2_1_gdm_ogtt_eval",
    "task2_1",
    "text_task2",
    "gdm_ogtt",
    "gdm_ogtt_eval",
    "task5_1_lactation_drug_safety",
    "task5_1",
    "lactation_drug_safety",
    "lactmed_drug_safety",
    "task8_2_lactation_risk_level",
    "task8_2",
    "lactation_risk_level",
    "lactmed_risk_level",
    "task25_1_interpret_excel_lab_report",
    "task25_1",
    "interpret_excel_lab_report",
    "interpret_lab_exam_records",
    "task3_1_immune_infection_label",
    "task3_1",
    "task3_text",
    "immune_infection",
    "task4_1_maternal_thrombosis_risk",
    "task4_1",
    "task4_text",
    "maternal_thrombosis",
    "task8_1_neonatal_feeding_labels",
    "task8_1",
    "task8",
    "neonatal_feeding",
    "task8_1_lactation_labels",
    "task8_1_lactation",
    "task8_lactation",
    "lactation_labels",
    "task8_1_preterm_gut_labels",
    "task8_1_preterm_gut",
    "task8_preterm_gut",
    "preterm_gut_labels",
    "task20_1_pph_classification",
    "task20_1",
    "text_task20",
    "pph_classification",
}

GENETIC_KNOWN_ALIASES = {
    "M2-06",
    "M2-07",
    "M2-08",
    "genetic_wes_risk",
    "genetic_nipt_risk",
    "genetic_cnv_risk",
    "genetic_task10",
    "genetic_task11",
    "genetic_task12",
    "genetic_report_interpretation",
    "task10_1_interpret_nipt_cma_report",
    "task10_1",
    "interpret_nipt_cma_report",
    "nipt_cma_report",
}

TIME_SERIES_FALLBACK_TASKS = [
    {
        "task_name": f"time_series_task{index}",
        "source": TIME_SERIES_SOURCE,
        "route_aliases": [],
        "load_strategy": "time_series_service",
    }
    for index in range(1, 12)
]

_module_load_lock = threading.Lock()
_cv_module: Any | None = None
_cv_module_error: str | None = None
_text_module: Any | None = None
_text_module_error: str | None = None
_time_series_module: Any | None = None
_time_series_module_error: str | None = None
_genetic_module: Any | None = None
_genetic_module_error: str | None = None
_cached_app: Any | None = None


def _import_fastapi_components() -> tuple[Any, Any, Any, Any, Any]:
    try:
        fastapi_mod = import_module("fastapi")
        responses_mod = import_module("fastapi.responses")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FastAPI is required for clinmaia.inference.app. "
            "Install optional dependencies with: uv sync --extra agent"
        ) from exc
    return (
        fastapi_mod.FastAPI,
        fastapi_mod.HTTPException,
        fastapi_mod.Request,
        fastapi_mod.Body,
        responses_mod.JSONResponse,
    )


def _http_exception(status_code: int, detail: Any) -> Exception:
    _, http_exception_cls, _, _, _ = _import_fastapi_components()
    exc: Exception = http_exception_cls(status_code=status_code, detail=detail)
    return exc


def _is_http_exception(exc: BaseException) -> bool:
    try:
        _, http_exception_cls, _, _, _ = _import_fastapi_components()
        return isinstance(exc, http_exception_cls)
    except RuntimeError:
        return False


def is_loopback_host(host: str) -> bool:
    """Return True iff ``host`` resolves strictly to a loopback interface."""
    normalized = host.strip().lower()
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return bool(ipaddress.ip_address(normalized).is_loopback)
    except ValueError:
        return False


def configured_inference_api_key(override: str | None = None) -> str:
    """Return the configured inference API key from override or ``CLINMAIA_INFERENCE_API_KEY``."""
    if override is not None:
        return override.strip()
    return os.environ.get("CLINMAIA_INFERENCE_API_KEY", "").strip()


def verify_inference_request_auth(request: Any, *, api_key_override: str | None = None) -> None:
    """Validate Bearer or ``X-API-Key`` credentials when an inference API key is configured."""
    expected = configured_inference_api_key(api_key_override)
    if not expected:
        return
    headers = request.headers
    auth_header = str(headers.get("authorization") or "").strip()
    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    if not token:
        token = str(headers.get("x-api-key") or "").strip()
    if not token or not hmac.compare_digest(token, expected):
        raise _http_exception(401, "Missing or invalid API key.")


def _get_cv_module() -> Any:
    global _cv_module, _cv_module_error
    if _cv_module is not None:
        return _cv_module
    with _module_load_lock:
        if _cv_module is not None:
            return _cv_module
        if _cv_module_error is not None:
            raise _http_exception(503, _cv_module_error)
        try:
            _cv_module = import_module("clinmaia.inference.cv.service")
            return _cv_module
        except Exception as exc:
            _cv_module_error = f"failed to initialize {CV_SOURCE}: {exc}"
            raise _http_exception(503, _cv_module_error) from exc


def _get_text_module() -> Any:
    global _text_module, _text_module_error
    if _text_module is not None:
        return _text_module
    with _module_load_lock:
        if _text_module is not None:
            return _text_module
        if _text_module_error is not None:
            raise _http_exception(503, _text_module_error)
        try:
            _text_module = import_module("clinmaia.inference.text.service")
            return _text_module
        except Exception as exc:
            _text_module_error = f"failed to initialize {TEXT_SOURCE}: {exc}"
            raise _http_exception(503, _text_module_error) from exc


def _get_time_series_module() -> Any:
    global _time_series_module, _time_series_module_error
    if _time_series_module is not None:
        return _time_series_module
    with _module_load_lock:
        if _time_series_module is not None:
            return _time_series_module
        if _time_series_module_error is not None:
            raise _http_exception(503, _time_series_module_error)
        try:
            _time_series_module = import_module("clinmaia.inference.timeseries.service")
            return _time_series_module
        except Exception as exc:
            _time_series_module_error = f"failed to initialize {TIME_SERIES_SOURCE}: {exc}"
            raise _http_exception(503, _time_series_module_error) from exc


def _get_genetic_module() -> Any:
    global _genetic_module, _genetic_module_error
    if _genetic_module is not None:
        return _genetic_module
    with _module_load_lock:
        if _genetic_module is not None:
            return _genetic_module
        if _genetic_module_error is not None:
            raise _http_exception(503, _genetic_module_error)
        try:
            _genetic_module = import_module("clinmaia.inference.genetics.service")
            return _genetic_module
        except Exception as exc:
            _genetic_module_error = f"failed to initialize {GENETIC_SOURCE}: {exc}"
            raise _http_exception(503, _genetic_module_error) from exc


def _normalize_path_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sample = payload.get("sample", payload)
    if not isinstance(sample, dict):
        raise _http_exception(400, "sample must be a JSON object")
    return sample


def _task_source(task_name: Any) -> str:
    if not isinstance(task_name, str) or not task_name.strip():
        raise _http_exception(400, "task_name must be a non-empty string")
    if task_name in CV_KNOWN_ALIASES:
        return CV_SOURCE
    if task_name in TEXT_KNOWN_ALIASES:
        return TEXT_SOURCE
    if task_name in TIME_SERIES_KNOWN_ALIASES:
        return TIME_SERIES_SOURCE
    if task_name in GENETIC_KNOWN_ALIASES:
        return GENETIC_SOURCE

    for getter, source in (
        (_get_cv_module, CV_SOURCE),
        (_get_text_module, TEXT_SOURCE),
        (_get_time_series_module, TIME_SERIES_SOURCE),
        (_get_genetic_module, GENETIC_SOURCE),
    ):
        try:
            mod = getter()
            aliases = getattr(mod, "TASK_ALIASES", {})
            supported = getattr(mod, "SUPPORTED_TASKS", ())
            if task_name in aliases or task_name in supported:
                return source
        except Exception as exc:
            if _is_http_exception(exc):
                continue
            raise

    raise _http_exception(404, f"unsupported task_name: {task_name}")


def _service_health() -> dict[str, Any]:
    services: dict[str, Any] = {}

    try:
        cv_module = _get_cv_module()
        services[CV_SOURCE] = {
            "status": "ok" if cv_module._tool_functions_error is None else "degraded",
            "task_count": len(cv_module.TASK_METADATA),
            "loaded": True,
            "tools_loaded": cv_module._tool_functions is not None,
            "error": cv_module._tool_functions_error,
        }
    except Exception as exc:
        if not _is_http_exception(exc):
            raise
        services[CV_SOURCE] = {"status": "error", "loaded": False, "error": getattr(exc, "detail", str(exc))}

    try:
        text_module = _get_text_module()
        services[TEXT_SOURCE] = {
            "status": "ok",
            "task_count": len(text_module.TASK_METADATA),
            "loaded": True,
            "loaded_python_tasks": sorted(text_module._modules),
            "multitask_lora": text_module.multitask_lora_status(),
            "module_errors": dict(text_module._module_errors),
        }
    except Exception as exc:
        if not _is_http_exception(exc):
            raise
        services[TEXT_SOURCE] = {"status": "error", "loaded": False, "error": getattr(exc, "detail", str(exc))}

    try:
        ts_module = _get_time_series_module()
        service = getattr(ts_module, "_service", None)
        service_error = getattr(ts_module, "_service_error", None)
        service_health = (
            service.health()
            if service is not None
            else {"status": "error" if service_error else "not_loaded", "loaded": False, "error": service_error}
        )
        services[TIME_SERIES_SOURCE] = {
            "status": "error" if service_error else "ok",
            "loaded": service is not None,
            "configured": service_error is None,
            "task_count": len(getattr(ts_module, "SUPPORTED_TASKS", ())),
            "services": {getattr(ts_module, "SERVICE_SOURCE", TIME_SERIES_SOURCE): service_health},
        }
    except Exception as exc:
        if not _is_http_exception(exc):
            raise
        services[TIME_SERIES_SOURCE] = {
            "status": "error",
            "loaded": False,
            "task_count": len(TIME_SERIES_FALLBACK_TASKS),
            "error": getattr(exc, "detail", str(exc)),
        }

    try:
        services[GENETIC_SOURCE] = _get_genetic_module().health()
    except Exception as exc:
        if not _is_http_exception(exc):
            raise
        services[GENETIC_SOURCE] = {
            "status": "error",
            "loaded": False,
            "task_count": 3,
            "error": getattr(exc, "detail", str(exc)),
        }

    return services


def _task_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for getter, source in (
        (_get_cv_module, CV_SOURCE),
        (_get_text_module, TEXT_SOURCE),
        (_get_time_series_module, TIME_SERIES_SOURCE),
        (_get_genetic_module, GENETIC_SOURCE),
    ):
        try:
            entries.extend(getter()._task_entries())
        except Exception as exc:
            if not _is_http_exception(exc):
                raise
            entries.append({"source": source, "loaded": False, "error": getattr(exc, "detail", str(exc))})
    return entries


def _predict_cv_sync(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = _get_cv_module()._predict(task_name, sample)
    return result


def _predict_genetic_sync(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = _get_genetic_module()._predict(task_name, sample)
    return result


def _predict_time_series_sync(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = _get_time_series_module().get_service().predict(task_name, sample)
    return result


def _generate_time_series_sync(messages: list[dict[str, Any]], max_new_tokens: int) -> dict[str, Any]:
    # Resolve and initialize the time-series service inside the worker thread so
    # first-use model/processor loading never blocks the FastAPI event loop.
    result: dict[str, Any] = _get_time_series_module().get_service().generate_messages(messages, max_new_tokens)
    return result


async def _dispatch_prediction(source: str, task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    if source == CV_SOURCE:
        return await asyncio.to_thread(_predict_cv_sync, task_name, sample)
    if source == TEXT_SOURCE:
        text_result: dict[str, Any] = await _get_text_module()._predict(task_name, sample)
        return text_result
    if source == GENETIC_SOURCE:
        return await asyncio.to_thread(_predict_genetic_sync, task_name, sample)
    return await asyncio.to_thread(_predict_time_series_sync, task_name, sample)


def create_app(*, api_key: str | None = None) -> Any:
    """Build the FastAPI application for the ClinMAIA Unified Modality Inference Service."""
    fastapi_cls, http_exception_cls, request_cls, body_fn, json_response_cls = _import_fastapi_components()
    app = fastapi_cls(title="ClinMAIA Unified Modality Inference Service", version="1.0.0")

    @app.exception_handler(http_exception_cls)
    async def handle_http_exception(_: Any, error: Any) -> Any:
        return json_response_cls(status_code=error.status_code, content={"detail": error.detail})

    def health(request: Any) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        services = _service_health()
        task_count = sum(
            int(service.get("task_count", 0)) for service in services.values() if isinstance(service, dict)
        )
        return {
            "status": "ok"
            if any(service.get("loaded") for service in services.values() if isinstance(service, dict))
            else "degraded",
            "unified_service": True,
            "task_count": task_count,
            "services": services,
        }

    health.__annotations__ = {"request": request_cls, "return": dict[str, Any]}
    app.add_api_route("/health", health, methods=["GET"])

    def tasks(request: Any) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        supported_tasks = _task_entries()
        return {
            "task_count": sum(1 for task in supported_tasks if "task_name" in task),
            "supported_tasks": supported_tasks,
        }

    tasks.__annotations__ = {"request": request_cls, "return": dict[str, Any]}
    app.add_api_route("/tasks", tasks, methods=["GET"])

    required_body = body_fn(...)

    async def predict(request: Any, payload: dict[str, Any] = required_body) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        task_name = payload.get("task_name")
        source = _task_source(task_name)
        sample = payload.get("sample", {})
        if not isinstance(sample, dict):
            raise http_exception_cls(status_code=400, detail="sample must be a JSON object")
        return await _dispatch_prediction(source, str(task_name), sample)

    predict.__annotations__ = {"request": request_cls, "payload": dict[str, Any], "return": dict[str, Any]}
    app.add_api_route("/predict", predict, methods=["POST"])

    async def predict_by_path(
        task_name: str,
        request: Any,
        payload: dict[str, Any] = required_body,
    ) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        source = _task_source(task_name)
        sample = _normalize_path_payload(payload)
        return await _dispatch_prediction(source, task_name, sample)

    predict_by_path.__annotations__ = {
        "task_name": str,
        "request": request_cls,
        "payload": dict[str, Any],
        "return": dict[str, Any],
    }
    app.add_api_route("/predict/{task_name}", predict_by_path, methods=["POST"])

    async def internal_time_series_generate(
        request: Any,
        payload: dict[str, Any] = required_body,
    ) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        messages = payload.get("messages")
        if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
            raise http_exception_cls(status_code=400, detail="messages must be an array of objects")
        max_new_tokens = payload.get("max_new_tokens", 512)
        if not isinstance(max_new_tokens, int):
            raise http_exception_cls(status_code=400, detail="max_new_tokens must be an integer")
        return await asyncio.to_thread(_generate_time_series_sync, messages, max_new_tokens)

    internal_time_series_generate.__annotations__ = {
        "request": request_cls,
        "payload": dict[str, Any],
        "return": dict[str, Any],
    }
    app.add_api_route("/internal/time-series/generate", internal_time_series_generate, methods=["POST"])

    return app


def __getattr__(name: str) -> Any:
    global _cached_app
    if name == "app":
        if _cached_app is None:
            _cached_app = create_app()
        return _cached_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``clinmaia inference.serve``."""
    default_host = os.environ.get("CLINMAIA_INFERENCE_HOST") or os.environ.get("INFERENCE_HOST") or "127.0.0.1"
    default_port = int(os.environ.get("CLINMAIA_INFERENCE_PORT") or os.environ.get("INFERENCE_PORT") or "8020")

    parser = argparse.ArgumentParser(description="Serve the ClinMAIA Unified Modality Inference API.")
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host}).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port}).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    api_key = configured_inference_api_key()
    if not is_loopback_host(args.host) and not api_key:
        raise SystemExit(
            f"Refusing to bind non-loopback host {args.host!r} without CLINMAIA_INFERENCE_API_KEY configured."
        )

    configure_inference_environment()
    try:
        uvicorn = import_module("uvicorn")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Uvicorn is required to serve clinmaia.inference. "
            "Install optional dependencies with: uv sync --extra agent"
        ) from exc

    uvicorn.run(create_app(api_key=api_key or None), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
