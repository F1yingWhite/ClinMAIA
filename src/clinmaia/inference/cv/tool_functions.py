"""VLM-backed runtime entrypoints for all 13 ClinMAIA CV/imaging tasks."""

from __future__ import annotations

import importlib
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .placenta_mri_io import load_image_from_uri, normalize_placenta_mri_request
from .placenta_mri_montage import build_montage_from_dicom_urls
from .vlm_runtime import run_cv_vlm_api_task, run_mri_report_generation


def _materialize_uri(uri: str, suffix: str | None = None) -> str:
    parsed = urllib.parse.urlparse(str(uri).strip())
    if parsed.scheme in ("http", "https"):
        if suffix is None:
            suffix = Path(parsed.path).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_name = tmp.name
        urllib.request.urlretrieve(uri, tmp_name)
        return tmp_name
    if parsed.scheme == "file":
        return urllib.request.url2pathname(parsed.path)
    return str(uri).strip()


def _open_medical_rgb_image(path: str) -> Image.Image:
    """Read a standard image or single DICOM slice as PIL RGB."""
    try:
        pydicom = importlib.import_module("pydicom")
        ds = pydicom.dcmread(path)
        if hasattr(ds, "PixelData"):
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim > 2:
                arr = np.squeeze(arr)
            if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
                arr = arr[0]
            if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                arr_min = arr.min(axis=(0, 1), keepdims=True)
                arr_max = arr.max(axis=(0, 1), keepdims=True)
                denom = np.where((arr_max - arr_min) == 0, 1.0, arr_max - arr_min)
                scaled = (arr - arr_min) / denom
                return Image.fromarray((scaled * 255).astype(np.uint8)).convert("RGB")
            arr = arr - arr.min()
            if arr.max() > 0:
                arr = arr / arr.max()
            return Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")
    except Exception:
        pass

    return Image.open(path).convert("RGB")


def _load_image_from_url(image_url: str) -> Image.Image:
    path = _materialize_uri(image_url, suffix=Path(str(image_url)).suffix or ".dcm")
    return _open_medical_rgb_image(path)


def _run_single_image_task(api_task: str, image_url: str, **kwargs: Any) -> dict[str, Any]:
    image = _load_image_from_url(image_url)
    return run_cv_vlm_api_task(api_task, image, **kwargs)


def estimate_food_nutrition_from_image(food_image_url: str, dish_id: str | None = None) -> dict[str, Any]:
    return _run_single_image_task("estimate_food_nutrition_from_image", food_image_url, dish_id=dish_id)


def classify_fetal_ultrasound_image(ultrasound_image_url: str) -> dict[str, Any]:
    return _run_single_image_task("classify_fetal_ultrasound_image", ultrasound_image_url)


def localize_fetal_region_ellipse(
    ultrasound_image_url: str,
    patient_id: str | None = None,
) -> dict[str, Any]:
    """Fit one ellipse around the main fetal region in an ultrasound image."""
    return _run_single_image_task("localize_fetal_region_ellipse", ultrasound_image_url, patient_id=patient_id)


def analyze_placenta_mri_phenotype(
    dicom_series_urls: list[str],
    modality_id: str | None = None,
    accno: str | None = None,
    mri_montage_image_url: str | None = None,
) -> dict[str, Any]:
    """Generate a placenta MRI report from a DICOM series or prebuilt 3x3 montage (M2-05)."""
    request = normalize_placenta_mri_request(
        {
            "dicom_series_urls": dicom_series_urls,
            "modality_id": modality_id,
            "accno": accno,
            "mri_montage_image_url": mri_montage_image_url,
        }
    )
    if request.get("mri_montage_image_url"):
        image = load_image_from_uri(request["mri_montage_image_url"])
    else:
        image = build_montage_from_dicom_urls(request["dicom_series_urls"])
    report_text = run_mri_report_generation(image)
    if not report_text:
        raise RuntimeError("VLM returned empty MRI report")
    return {
        "tool_name": "analyze_placenta_mri_phenotype",
        "modality_id": request.get("modality_id"),
        "accno": request.get("accno"),
        "report_text": report_text,
    }


def classify_fetal_ultrasound_plane(
    ultrasound_image_url: str,
    patient_id: str | None = None,
) -> dict[str, Any]:
    return _run_single_image_task("classify_fetal_ultrasound_plane", ultrasound_image_url, patient_id=patient_id)


def measure_fetal_head_circumference(
    ultrasound_image_url: str,
    pixel_size_mm: float,
    annotation_image_url: str | None = None,
) -> dict[str, Any]:
    return _run_single_image_task(
        "measure_fetal_head_circumference",
        ultrasound_image_url,
        pixel_size_mm=pixel_size_mm,
        annotation_image_url=annotation_image_url,
    )


def classify_cervical_image_type(
    cervical_image_url: str,
    image_name: str | None = None,
) -> dict[str, Any]:
    return _run_single_image_task("classify_cervical_image_type", cervical_image_url, image_name=image_name)


def predict_fundus_multilabel_conditions(
    fundus_image_url: str,
    decision_threshold: float | None = None,
) -> dict[str, Any]:
    del decision_threshold
    return _run_single_image_task("predict_fundus_multilabel_conditions", fundus_image_url)


def generate_ultrasound_report(
    ultrasound_montage_image_url: str,
    patient_id: str | None = None,
) -> dict[str, Any]:
    result = _run_single_image_task("generate_ultrasound_report", ultrasound_montage_image_url)
    if patient_id is not None:
        result["patient_id"] = patient_id
    return result


def amniotic_fluid_volume(ultrasound_montage_image_url: str) -> dict[str, Any]:
    return _run_single_image_task("amniotic_fluid_volume", ultrasound_montage_image_url)


def umbilical_cord_abnormality(ultrasound_montage_image_url: str) -> dict[str, Any]:
    return _run_single_image_task("umbilical_cord_abnormality", ultrasound_montage_image_url)


def postpartum_hemorrhage_risk(ultrasound_montage_image_url: str) -> dict[str, Any]:
    return _run_single_image_task("postpartum_hemorrhage_risk", ultrasound_montage_image_url)


def classify_chest_xray_image(
    chest_xray_image_url: str,
    image_name: str | None = None,
) -> dict[str, Any]:
    """Classify a neonatal chest X-ray as NORMAL or PNEUMONIA (M5-07)."""
    return _run_single_image_task("classify_chest_xray_image", chest_xray_image_url, image_name=image_name)


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "estimate_food_nutrition_from_image": estimate_food_nutrition_from_image,
    "classify_fetal_ultrasound_image": classify_fetal_ultrasound_image,
    "localize_fetal_region_ellipse": localize_fetal_region_ellipse,
    "analyze_placenta_mri_phenotype": analyze_placenta_mri_phenotype,
    "classify_fetal_ultrasound_plane": classify_fetal_ultrasound_plane,
    "measure_fetal_head_circumference": measure_fetal_head_circumference,
    "classify_cervical_image_type": classify_cervical_image_type,
    "predict_fundus_multilabel_conditions": predict_fundus_multilabel_conditions,
    "generate_ultrasound_report": generate_ultrasound_report,
    "amniotic_fluid_volume": amniotic_fluid_volume,
    "umbilical_cord_abnormality": umbilical_cord_abnormality,
    "postpartum_hemorrhage_risk": postpartum_hemorrhage_risk,
    "classify_chest_xray_image": classify_chest_xray_image,
}
