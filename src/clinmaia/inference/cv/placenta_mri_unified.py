"""Unified placenta MRI orchestration combining phenotype output and VLM report text."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from .formatters import merge_analyze_placenta_mri_phenotype
from .placenta_mri_io import (
    PlacentaMriRequest,
    apply_request_metadata,
    load_image_from_uri,
    normalize_placenta_mri_request,
)
from .placenta_mri_montage import build_montage_from_dicom_urls
from .vlm_runtime import run_mri_report_generation

PhenotypeFn = Callable[..., dict[str, Any]]


def vlm_report_enabled() -> bool:
    return os.environ.get("CV_PLACENTA_MRI_VLM_REPORT", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def resolve_montage_image(request: PlacentaMriRequest) -> Any:
    """Return a PIL RGB montage image for placenta MRI VLM report generation."""
    montage_url = request.get("mri_montage_image_url")
    if montage_url:
        max_size = int(os.environ.get("CV_VLM_MAX_IMAGE_SIZE", "1024"))
        return load_image_from_uri(montage_url, max_size=max_size)
    return build_montage_from_dicom_urls(request["dicom_series_urls"])


def generate_vlm_report(request: PlacentaMriRequest) -> tuple[str | None, str | None]:
    if not vlm_report_enabled():
        return None, None
    try:
        montage = resolve_montage_image(request)
        report_text = run_mri_report_generation(montage)
        if not report_text:
            return None, "VLM returned empty MRI report"
        return report_text, None
    except Exception as exc:
        return None, str(exc)


def run_placenta_mri_unified(
    phenotype: dict[str, Any],
    payload: dict[str, Any] | PlacentaMriRequest,
) -> dict[str, Any]:
    request = normalize_placenta_mri_request(dict(payload))
    base = apply_request_metadata(phenotype, request)
    report_text, report_error = generate_vlm_report(request)
    return merge_analyze_placenta_mri_phenotype(
        base,
        report_text=report_text,
        report_error=report_error,
    )


def run_placenta_mri_unified_from_payload(
    payload: dict[str, Any],
    *,
    phenotype_fn: PhenotypeFn,
) -> dict[str, Any]:
    request = normalize_placenta_mri_request(payload)
    phenotype = phenotype_fn(
        dicom_series_urls=request["dicom_series_urls"],
        modality_id=request.get("modality_id"),
        accno=request.get("accno"),
    )
    return run_placenta_mri_unified(phenotype, request)
