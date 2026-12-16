"""Placenta MRI HTTP request normalization and safe URI materialization helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict

from PIL import Image

from ..media_security import materialize_media_uri, materialize_media_uris


class PlacentaMriRequest(TypedDict, total=False):
    dicom_series_urls: list[str]
    mri_montage_image_url: str
    modality_id: str
    accno: str


PLACENTA_MRI_REQUIRED_INPUT_FIELDS: tuple[str, ...] = ()
PLACENTA_MRI_OPTIONAL_INPUT_FIELDS = ("dicom_series_urls", "mri_montage_image_url", "modality_id", "accno")
PLACENTA_MRI_PHENOTYPE_OUTPUT_FIELDS = (
    "placenta_type",
    "placenta_type_probabilities",
    "implant_probability",
    "hemorrhage_probability",
    "myoma_probability",
)


def normalize_placenta_mri_request(payload: dict[str, Any]) -> PlacentaMriRequest:
    raw_montage = payload.get("mri_montage_image_url")
    montage_url = str(raw_montage).strip() if raw_montage is not None and str(raw_montage).strip() else ""

    raw_urls = payload.get("dicom_series_urls")
    urls: list[str] = []
    if raw_urls is not None:
        if not isinstance(raw_urls, list):
            raise ValueError("dicom_series_urls must be a non-empty array of URL strings")
        urls = [str(item).strip() for item in raw_urls if str(item).strip()]
        if not urls and not montage_url:
            raise ValueError("dicom_series_urls must contain at least one non-empty URL")

    if not urls and not montage_url:
        raise ValueError("either non-empty dicom_series_urls or mri_montage_image_url is required")

    request: PlacentaMriRequest = {}
    if urls:
        request["dicom_series_urls"] = urls
    if montage_url:
        request["mri_montage_image_url"] = montage_url
    for key in ("modality_id", "accno"):
        value = payload.get(key)
        if value is not None and str(value).strip():
            request[key] = str(value).strip()  # type: ignore[literal-required]
    return request


def load_image_from_uri(uri: str, *, max_size: int | None = None) -> Image.Image:
    """Safely load an RGB PIL image from an allowed local path or allowlisted URL."""
    with materialize_media_uri(uri) as path, Image.open(path) as image:
        rgb = image.convert("RGB")
        if max_size is not None and max(rgb.size) > max_size:
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return rgb.copy()


@contextmanager
def materialize_dicom_series(urls: list[str]) -> Iterator[list[Path]]:
    """Safely materialize DICOM series URIs into a request-scoped temporary directory."""
    with materialize_media_uris(urls, suffix=".dcm") as paths:
        for local_path in paths:
            if not local_path.exists():
                raise FileNotFoundError(f"DICOM path does not exist after materialize: {local_path}")
        yield paths


def apply_request_metadata(phenotype: dict[str, Any], request: PlacentaMriRequest) -> dict[str, Any]:
    merged = dict(phenotype)
    merged["tool_name"] = "analyze_placenta_mri_phenotype"
    if request.get("modality_id") is not None:
        merged["modality_id"] = request["modality_id"]
    if request.get("accno") is not None:
        merged["accno"] = request["accno"]
    return merged
