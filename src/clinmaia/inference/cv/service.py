"""ClinMAIA CV / Imaging modality inference service (13 obstetric & neonatal imaging tasks)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import threading
from collections.abc import Callable, Sequence
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ..app import configured_inference_api_key, is_loopback_host, verify_inference_request_auth

SERVICE_NAME = "cv_tools_service"

TASK_METADATA: dict[str, dict[str, Any]] = {
    "estimate_food_nutrition_from_image": {
        "title": "Food nutrition estimation",
        "description": "Estimate food mass, calories, fat, carbohydrates, and protein from one food image.",
        "required_fields": ["food_image_url"],
        "optional_fields": ["dish_id"],
        "input_schema": {
            "food_image_url": "string: local path, file:// URI, or http(s) URL",
            "dish_id": "optional string",
        },
    },
    "classify_fetal_ultrasound_image": {
        "title": "Fetal ultrasound image classification",
        "description": "Classify one fetal ultrasound image as normal or malignant.",
        "required_fields": ["ultrasound_image_url"],
        "optional_fields": [],
        "input_schema": {"ultrasound_image_url": "string: local path, file:// URI, or http(s) URL"},
    },
    "localize_fetal_region_ellipse": {
        "title": "Fetal region ellipse localization (M2-01)",
        "description": "Localize the main fetal region in one ultrasound image as a fitted ellipse.",
        "paper_task_id": "M2-01",
        "required_fields": ["ultrasound_image_url"],
        "optional_fields": ["patient_id"],
        "input_schema": {
            "ultrasound_image_url": "string: local path, file:// URI, or http(s) URL",
            "patient_id": "optional string",
        },
    },
    "analyze_placenta_mri_phenotype": {
        "title": "Placenta MRI report generation (M2-05)",
        "description": "Generate a Chinese MRI report from a placenta MRI DICOM series or montage image.",
        "paper_task_id": "M2-05",
        "required_fields": [],
        "required_any_of": ["dicom_series_urls", "mri_montage_image_url"],
        "optional_fields": ["dicom_series_urls", "mri_montage_image_url", "modality_id", "accno"],
        "input_schema": {
            "dicom_series_urls": "optional array[string]: local paths, file:// URIs, or http(s) URLs (required if mri_montage_image_url is omitted)",
            "modality_id": "optional string",
            "accno": "optional string",
            "mri_montage_image_url": "optional string: prebuilt MRI montage image URL (required if dicom_series_urls is omitted)",
        },
    },
    "classify_fetal_ultrasound_plane": {
        "title": "Fetal ultrasound plane classification (M2-02)",
        "description": "Classify one obstetric ultrasound image into one of six standard fetal planes.",
        "paper_task_id": "M2-02",
        "required_fields": ["ultrasound_image_url"],
        "optional_fields": ["patient_id"],
        "input_schema": {
            "ultrasound_image_url": "string: local path, file:// URI, or http(s) URL",
            "patient_id": "optional string",
        },
    },
    "measure_fetal_head_circumference": {
        "title": "Fetal head circumference measurement (M2-03)",
        "description": "Measure fetal head ellipse geometry and circumference from one ultrasound image.",
        "paper_task_id": "M2-03",
        "required_fields": ["ultrasound_image_url", "pixel_size_mm"],
        "optional_fields": ["annotation_image_url"],
        "input_schema": {
            "ultrasound_image_url": "string: local path, file:// URI, or http(s) URL",
            "pixel_size_mm": "number: millimeters per pixel",
            "annotation_image_url": "optional string: local path, file:// URI, or http(s) URL",
        },
    },
    "classify_cervical_image_type": {
        "title": "Cervical image type classification",
        "description": "Classify one cervical image into Type_1, Type_2, or Type_3.",
        "required_fields": ["cervical_image_url"],
        "optional_fields": ["image_name"],
        "input_schema": {
            "cervical_image_url": "string: local path, file:// URI, or http(s) URL",
            "image_name": "optional string",
        },
    },
    "predict_fundus_multilabel_conditions": {
        "title": "Fundus condition classification",
        "description": "Predict one fundus condition label from one fundus image.",
        "required_fields": ["fundus_image_url"],
        "optional_fields": ["decision_threshold"],
        "input_schema": {
            "fundus_image_url": "string: local path, file:// URI, or http(s) URL",
            "decision_threshold": "optional number (legacy compatibility parameter)",
        },
    },
    "generate_ultrasound_report": {
        "title": "Ultrasound report generation (M2-04)",
        "description": "Generate a Chinese ultrasound report from one ultrasound montage image.",
        "paper_task_id": "M2-04",
        "required_fields": ["ultrasound_montage_image_url"],
        "optional_fields": ["patient_id"],
        "input_schema": {
            "ultrasound_montage_image_url": "string: local path, file:// URI, or http(s) URL",
            "patient_id": "optional string",
        },
    },
    "amniotic_fluid_volume": {
        "title": "Amniotic fluid volume classification (M3-01)",
        "description": "Classify amniotic fluid volume from one obstetric ultrasound montage image.",
        "paper_task_id": "M3-01",
        "required_fields": ["ultrasound_montage_image_url"],
        "optional_fields": [],
        "input_schema": {"ultrasound_montage_image_url": "string: local path, file:// URI, or http(s) URL"},
    },
    "umbilical_cord_abnormality": {
        "title": "Umbilical cord abnormality classification",
        "description": "Detect nuchal cord and abnormal insertion from one obstetric ultrasound montage image.",
        "required_fields": ["ultrasound_montage_image_url"],
        "optional_fields": [],
        "input_schema": {"ultrasound_montage_image_url": "string: local path, file:// URI, or http(s) URL"},
    },
    "postpartum_hemorrhage_risk": {
        "title": "Postpartum hemorrhage risk classification (M4-06)",
        "description": "Predict blood loss of at least 1000 mL from one pre-delivery ultrasound montage image.",
        "paper_task_id": "M4-06",
        "required_fields": ["ultrasound_montage_image_url"],
        "optional_fields": [],
        "input_schema": {"ultrasound_montage_image_url": "string: local path, file:// URI, or http(s) URL"},
    },
    "classify_chest_xray_image": {
        "title": "Neonatal chest X-ray classification (M5-07)",
        "description": "Classify one neonatal chest X-ray image as NORMAL or PNEUMONIA.",
        "paper_task_id": "M5-07",
        "required_fields": ["chest_xray_image_url"],
        "optional_fields": ["image_name"],
        "input_schema": {
            "chest_xray_image_url": "string: local path, file:// URI, or http(s) URL",
            "image_name": "optional string",
        },
    },
}

TASK_ALIASES: dict[str, str] = {task_name: task_name for task_name in TASK_METADATA}
TASK_ALIASES.update(
    {
        "food_nutrition": "estimate_food_nutrition_from_image",
        "fetal_ultrasound": "classify_fetal_ultrasound_image",
        "fetal_ellipse": "localize_fetal_region_ellipse",
        "fetal_segmentation": "localize_fetal_region_ellipse",
        "placenta_mri": "analyze_placenta_mri_phenotype",
        "fetal_plane": "classify_fetal_ultrasound_plane",
        "head_circumference": "measure_fetal_head_circumference",
        "cervical_type": "classify_cervical_image_type",
        "fundus_conditions": "predict_fundus_multilabel_conditions",
        "ultrasound_report": "generate_ultrasound_report",
        "chest_xray": "classify_chest_xray_image",
        "M2-01": "localize_fetal_region_ellipse",
        "M2-02": "classify_fetal_ultrasound_plane",
        "M2-03": "measure_fetal_head_circumference",
        "M2-04": "generate_ultrasound_report",
        "M2-05": "analyze_placenta_mri_phenotype",
        "M3-01": "amniotic_fluid_volume",
        "M4-06": "postpartum_hemorrhage_risk",
        "M5-07": "classify_chest_xray_image",
    }
)

_tool_functions: dict[str, Callable[..., dict[str, Any]]] | None = None
_tool_functions_error: str | None = None
_tool_load_lock = threading.Lock()


def _resolve_task_name(task_name: Any) -> str:
    if not isinstance(task_name, str) or not task_name.strip():
        raise HTTPException(status_code=400, detail="task_name must be a non-empty string")
    if task_name not in TASK_ALIASES:
        raise HTTPException(status_code=404, detail=f"unsupported task_name: {task_name}")
    return TASK_ALIASES[task_name]


def _validate_sample(task_name: str, sample: Any) -> dict[str, Any]:
    if not isinstance(sample, dict):
        raise HTTPException(status_code=400, detail="sample must be a JSON object")
    metadata = TASK_METADATA[task_name]
    allowed_fields = (
        set(metadata.get("required_fields", ()))
        | set(metadata.get("optional_fields", ()))
        | set(metadata.get("required_any_of", ()))
    )
    unexpected = sorted(key for key in sample if key not in allowed_fields)
    if unexpected:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "unexpected field(s)",
                "task_name": task_name,
                "unexpected_fields": unexpected,
            },
        )
    missing = [field for field in metadata["required_fields"] if field not in sample]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "missing required field(s)",
                "task_name": task_name,
                "missing_fields": missing,
            },
        )
    required_any_of = list(metadata.get("required_any_of", ()))
    if required_any_of and not any(
        sample.get(field) not in (None, "", [])
        and (not isinstance(sample.get(field), str) or sample[field].strip())
        for field in required_any_of
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "message": "missing required field(s)",
                "task_name": task_name,
                "required_any_of": required_any_of,
            },
        )
    return sample


def _normalize_path_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sample = payload.get("sample", payload)
    if not isinstance(sample, dict):
        raise HTTPException(status_code=400, detail="sample must be a JSON object")
    return sample


def _load_tool_functions() -> dict[str, Callable[..., dict[str, Any]]]:
    global _tool_functions
    global _tool_functions_error
    if _tool_functions is not None:
        return _tool_functions
    with _tool_load_lock:
        if _tool_functions is not None:
            return _tool_functions
        if _tool_functions_error is not None:
            raise HTTPException(status_code=503, detail=_tool_functions_error)
        try:
            module = importlib.import_module("clinmaia.inference.cv.tool_functions")
            loaded = dict(module.TOOL_FUNCTIONS)
            missing = set(TASK_METADATA) - set(loaded)
            if missing:
                raise RuntimeError(f"tool_functions.TOOL_FUNCTIONS missing tasks: {', '.join(sorted(missing))}")
            _tool_functions = loaded
            return _tool_functions
        except Exception as exc:
            _tool_functions_error = f"failed to initialize {SERVICE_NAME}: {exc}"
            raise HTTPException(status_code=503, detail=_tool_functions_error) from exc


def _predict(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    canonical_task_name = _resolve_task_name(task_name)
    validated_sample = _validate_sample(canonical_task_name, sample)
    tool_functions = _load_tool_functions()
    try:
        return tool_functions[canonical_task_name](**validated_sample)
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (FileNotFoundError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc


def _task_entries() -> list[dict[str, Any]]:
    return [
        {
            "task_name": task_name,
            "source": SERVICE_NAME,
            "route_aliases": sorted(
                alias for alias, mapped in TASK_ALIASES.items() if mapped == task_name and alias != task_name
            ),
            "loaded": _tool_functions is not None,
            "load_strategy": "lazy_on_first_predict",
            **metadata,
        }
        for task_name, metadata in TASK_METADATA.items()
    ]


def create_app(*, api_key: str | None = None) -> FastAPI:
    app = FastAPI(title="ClinMAIA CV Inference Service", version="1.0.0")

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return {
            "status": "ok" if _tool_functions_error is None else "degraded",
            "service": SERVICE_NAME,
            "task_count": len(TASK_METADATA),
            "tools_loaded": _tool_functions is not None,
            "tools_error": _tool_functions_error,
        }

    @app.get("/tasks")
    def tasks(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return {"supported_tasks": _task_entries()}

    @app.post("/predict")
    async def predict(request: Request, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        verify_inference_request_auth(request, api_key_override=api_key)
        task_name = _resolve_task_name(payload.get("task_name"))
        sample = _validate_sample(task_name, payload.get("sample", {}))
        return await asyncio.to_thread(_predict, task_name, sample)

    @app.post("/predict/{task_name}")
    async def predict_by_path(
        task_name: str,
        request: Request,
        payload: dict[str, Any] = Body(...),  # noqa: B008
    ) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return await asyncio.to_thread(_predict, task_name, _normalize_path_payload(payload))

    return app


def main(argv: Sequence[str] | None = None) -> int:
    default_host = os.environ.get("CV_INFERENCE_HOST", "127.0.0.1")
    default_port = int(os.environ.get("CV_INFERENCE_PORT", "8010"))

    parser = argparse.ArgumentParser(description="Serve the standalone ClinMAIA CV Inference API.")
    parser.add_argument("--host", default=default_host, help=f"Bind host (default: {default_host}).")
    parser.add_argument("--port", type=int, default=default_port, help=f"Bind port (default: {default_port}).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    api_key = configured_inference_api_key()
    if not is_loopback_host(args.host) and not api_key:
        raise SystemExit(
            f"Refusing to bind non-loopback host {args.host!r} without CLINMAIA_INFERENCE_API_KEY configured."
        )

    import uvicorn

    uvicorn.run(create_app(api_key=api_key or None), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
