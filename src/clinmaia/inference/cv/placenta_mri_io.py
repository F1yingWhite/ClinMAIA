"""Placenta MRI HTTP request normalization and URI materialization helpers."""

from __future__ import annotations

import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, TypedDict

from PIL import Image


class PlacentaMriRequest(TypedDict, total=False):
    dicom_series_urls: list[str]
    mri_montage_image_url: str
    modality_id: str
    accno: str


PLACENTA_MRI_REQUIRED_INPUT_FIELDS = ("dicom_series_urls",)
PLACENTA_MRI_OPTIONAL_INPUT_FIELDS = ("modality_id", "accno", "mri_montage_image_url")
PLACENTA_MRI_PHENOTYPE_OUTPUT_FIELDS = (
    "placenta_type",
    "placenta_type_probabilities",
    "implant_probability",
    "hemorrhage_probability",
    "myoma_probability",
)


def materialize_uri(uri: str, suffix: str | None = None) -> str:
    """Resolve local paths, ``file://`` URIs, and ``http(s)://`` URLs to a local path."""
    parsed = urllib.parse.urlparse(uri.strip())
    if parsed.scheme in ("http", "https"):
        if suffix is None:
            suffix = Path(parsed.path).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_name = tmp.name
        urllib.request.urlretrieve(uri, tmp_name)
        return tmp_name
    if parsed.scheme == "file":
        return urllib.request.url2pathname(parsed.path)
    return uri.strip()


def normalize_placenta_mri_request(payload: dict[str, Any]) -> PlacentaMriRequest:
    raw_urls = payload.get("dicom_series_urls")
    if not isinstance(raw_urls, list) or not raw_urls:
        raise ValueError("dicom_series_urls must be a non-empty array of URL strings")
    urls = [str(item).strip() for item in raw_urls if str(item).strip()]
    if not urls:
        raise ValueError("dicom_series_urls must contain at least one non-empty URL")

    request: PlacentaMriRequest = {"dicom_series_urls": urls}
    for key in ("mri_montage_image_url", "modality_id", "accno"):
        value = payload.get(key)
        if value is not None and str(value).strip():
            request[key] = str(value).strip()  # type: ignore[literal-required]
    return request


def load_image_from_uri(uri: str, *, max_size: int | None = None) -> Image.Image:
    path = materialize_uri(uri)
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if max_size is not None and max(rgb.size) > max_size:
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return rgb.copy()


def materialize_dicom_series(urls: list[str]) -> list[Path]:
    paths: list[Path] = []
    for url in urls:
        local_path = Path(materialize_uri(url, suffix=".dcm"))
        if not local_path.exists():
            raise FileNotFoundError(f"DICOM path does not exist after materialize: {local_path}")
        paths.append(local_path)
    return paths


def apply_request_metadata(phenotype: dict[str, Any], request: PlacentaMriRequest) -> dict[str, Any]:
    merged = dict(phenotype)
    merged["tool_name"] = "analyze_placenta_mri_phenotype"
    if request.get("modality_id") is not None:
        merged["modality_id"] = request["modality_id"]
    if request.get("accno") is not None:
        merged["accno"] = request["accno"]
    return merged
