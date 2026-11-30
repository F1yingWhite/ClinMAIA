"""Map obstetric VLM task outputs to ClinMAIA CV API response schemas."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

FUNDUS_CLASS_NAMES = ("N", "D", "G", "C", "A", "H", "M", "O")
CERVIX_CLASS_NAMES = ("Type_1", "Type_2", "Type_3")
FETAL_PLANE_CLASS_NAMES = (
    "Fetal abdomen",
    "Fetal brain",
    "Fetal femur",
    "Fetal thorax",
    "Maternal cervix",
    "Other",
)
AMNIOTIC_FLUID_CLASS_NAMES = ("normal", "polyhydramnios", "oligohydramnios")
NUTRITION_API_FIELDS = ("mass_g", "calories_kcal", "fat_g", "carbohydrates_g", "protein_g")
NUTRITION_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "mass_g": ("mass_g", "mass"),
    "calories_kcal": ("calories", "calories_kcal", "kcal"),
    "fat_g": ("fat_g", "fat"),
    "carbohydrates_g": ("carb_g", "carbs_g", "carbohydrates_g", "carbohydrates", "carbs"),
    "protein_g": ("protein_g", "protein"),
}
NUTRITION_UNITS = {
    "mass_g": "g",
    "calories_kcal": "kcal",
    "fat_g": "g",
    "carbohydrates_g": "g",
    "protein_g": "g",
}
FETAL_ULTRASOUND_CLASS_NAMES = ("normal", "malignant")
FETAL_SEGMENTATION_ELLIPSE_ALIASES: dict[str, tuple[str, ...]] = {
    "cx": ("cx", "center_x", "center_x_px"),
    "cy": ("cy", "center_y", "center_y_px"),
    "major_axis": ("major_axis", "semi_axis_a", "semi_axes_a", "a"),
    "minor_axis": ("minor_axis", "semi_axis_b", "semi_axes_b", "b"),
    "angle": ("angle", "angle_deg", "angle_rad", "rotation"),
}
CHEST_XRAY_CLASS_NAMES = ("NORMAL", "PNEUMONIA")
HEAD_CIRCUMFERENCE_MM_KEYS = ("head_circumference_mm", "hc_mm", "head_circumference")
HEAD_CIRCUMFERENCE_PX_KEYS: dict[str, tuple[str, ...]] = {
    "center_x_px": ("center_x_px", "center_x", "cx_px", "cx"),
    "center_y_px": ("center_y_px", "center_y", "cy_px", "cy"),
    "semi_axis_a_px": ("semi_axis_a_px", "semi_axes_a_px", "semi_axis_a", "a_px"),
    "semi_axis_b_px": ("semi_axis_b_px", "semi_axes_b_px", "semi_axis_b", "b_px"),
}
HEAD_CIRCUMFERENCE_MM_GEOMETRY_KEYS: dict[str, tuple[str, ...]] = {
    "center_x_mm": ("center_x_mm",),
    "center_y_mm": ("center_y_mm",),
    "semi_axes_a_mm": ("semi_axes_a_mm", "semi_axis_a_mm"),
    "semi_axes_b_mm": ("semi_axes_b_mm", "semi_axis_b_mm"),
}
HEAD_CIRCUMFERENCE_ANGLE_KEYS = ("angle_deg", "angle_degree", "angle_degrees")
HEAD_CIRCUMFERENCE_ANGLE_RAD_KEYS = ("angle_rad", "angle")
PLACENTA_MRI_TYPE_NAMES = ("正常", "边缘性前置胎盘", "部分性前置胎盘", "中央性前置胎盘")
PLACENTA_MRI_TYPE_ALIASES: dict[str, str] = {
    "边缘性": "边缘性前置胎盘",
    "部分性": "部分性前置胎盘",
    "中央性": "中央性前置胎盘",
    "边缘性前置": "边缘性前置胎盘",
    "部分性前置": "部分性前置胎盘",
    "中央性前置": "中央性前置胎盘",
}
PLACENTA_MRI_RISK_FIELDS = ("implant_probability", "hemorrhage_probability", "myoma_probability")
PLACENTA_MRI_RISK_ALIASES: dict[str, tuple[str, ...]] = {
    "implant_probability": ("implant_probability", "has_implant", "implant"),
    "hemorrhage_probability": ("hemorrhage_probability", "has_hemorrhage", "hemorrhage"),
    "myoma_probability": ("myoma_probability", "has_myoma", "myoma"),
}


def _one_hot_class_probabilities(label: str, class_names: tuple[str, ...]) -> dict[str, float]:
    return {name: 1.0 if name == label else 0.0 for name in class_names}


def _to_finite_float(value: Any, *, non_negative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"numeric field must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"numeric field must be finite, got {value!r}")
    return max(0.0, number) if non_negative else number


def _first_present(parsed: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in parsed:
            return parsed[key]
    return None


def _classification_label_from_parsed(
    parsed: dict[str, Any] | str | None,
    *,
    normalize_label: Callable[[Any], str | None],
    class_names: tuple[str, ...],
    task_name: str,
) -> str:
    if isinstance(parsed, dict):
        label = normalize_label(parsed.get("label"))
    elif isinstance(parsed, str):
        label = normalize_label(parsed)
    else:
        label = None
    if label is None:
        raise ValueError(f"{task_name} VLM output must contain a single label in {class_names}; got: {parsed!r}")
    return label


def _normalize_fundus_label(raw: Any) -> str | None:
    if raw is None:
        return None
    label = str(raw).strip()
    if not label:
        return None
    if label.upper() in FUNDUS_CLASS_NAMES:
        return label.upper()
    return None


def format_predict_fundus_multilabel_conditions(
    parsed: dict[str, Any] | str | None,
    *,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    del decision_threshold
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=_normalize_fundus_label,
        class_names=FUNDUS_CLASS_NAMES,
        task_name="fundus_multilabel",
    )
    return {"tool_name": "predict_fundus_multilabel_conditions", "predicted_label": label}


def _normalize_cervix_label(raw: Any) -> str | None:
    if raw is None:
        return None
    label = str(raw).strip()
    if not label:
        return None
    if label in CERVIX_CLASS_NAMES:
        return label
    compact = label.replace(" ", "_").replace("-", "_")
    for candidate in CERVIX_CLASS_NAMES:
        if compact.lower() == candidate.lower():
            return candidate
    type_number = re.search(r"类型\s*([123])", label) or re.search(r"Type[_\s-]*([123])", label, flags=re.IGNORECASE)
    if type_number is not None:
        return f"Type_{type_number.group(1)}"
    if label in {"1", "2", "3"}:
        return f"Type_{label}"
    return None


def format_classify_cervical_image_type(
    parsed: dict[str, Any] | str | None,
    *,
    image_name: str | None = None,
) -> dict[str, Any]:
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=_normalize_cervix_label,
        class_names=CERVIX_CLASS_NAMES,
        task_name="cervix_classification",
    )
    return {
        "tool_name": "classify_cervical_image_type",
        "image_name": image_name,
        "predicted_label": label,
        "class_probabilities": _one_hot_class_probabilities(label, CERVIX_CLASS_NAMES),
    }


def _normalize_fetal_plane_label(raw: Any) -> str | None:
    if raw is None:
        return None
    label = " ".join(str(raw).strip().split())
    if not label:
        return None
    lower_to_canonical = {name.lower(): name for name in FETAL_PLANE_CLASS_NAMES}
    return lower_to_canonical.get(label.lower())


def format_classify_fetal_ultrasound_plane(
    parsed: dict[str, Any] | str | None,
    *,
    patient_id: str | None = None,
) -> dict[str, Any]:
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=_normalize_fetal_plane_label,
        class_names=FETAL_PLANE_CLASS_NAMES,
        task_name="fetal_plane_classification",
    )
    return {
        "tool_name": "classify_fetal_ultrasound_plane",
        "patient_id": patient_id,
        "predicted_label": label,
        "class_probabilities": _one_hot_class_probabilities(label, FETAL_PLANE_CLASS_NAMES),
    }


def _normalize_fetal_ultrasound_label(raw: Any) -> str | None:
    if raw is None:
        return None
    label = str(raw).strip()
    if not label:
        return None
    lower = label.lower()
    if lower in FETAL_ULTRASOUND_CLASS_NAMES:
        return lower
    if "正常" in label or label in {"阴性", "negative"}:
        return "normal"
    if "恶性" in label or lower == "malignant":
        return "malignant"
    return None


def _fetal_segmentation_ellipse_from_parsed(parsed: dict[str, Any]) -> dict[str, float]:
    ellipse: dict[str, float] = {}
    for field, aliases in FETAL_SEGMENTATION_ELLIPSE_ALIASES.items():
        raw = _first_present(parsed, aliases)
        if raw is None:
            raise ValueError(f"fetal_segmentation VLM output is missing ellipse field {field!r}; got: {parsed!r}")
        ellipse[field] = _to_finite_float(raw, non_negative=field in {"major_axis", "minor_axis"})
    return ellipse


def format_fetal_segmentation(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError(f"fetal_segmentation VLM output must be a JSON object; got: {parsed!r}")
    return {"tool_name": "fetal_segmentation", "ellipse": _fetal_segmentation_ellipse_from_parsed(parsed)}


def format_classify_fetal_ultrasound_image(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=_normalize_fetal_ultrasound_label,
        class_names=FETAL_ULTRASOUND_CLASS_NAMES,
        task_name="classify_fetal_ultrasound_image",
    )
    return {
        "tool_name": "classify_fetal_ultrasound_image",
        "predicted_label": label,
        "class_probabilities": _one_hot_class_probabilities(label, FETAL_ULTRASOUND_CLASS_NAMES),
    }


def _normalize_chest_xray_label(raw: Any) -> str | None:
    if raw is None:
        return None
    upper = str(raw).strip().upper()
    return upper if upper in CHEST_XRAY_CLASS_NAMES else None


def format_classify_chest_xray_image(
    parsed: dict[str, Any] | str | None,
    *,
    image_name: str | None = None,
) -> dict[str, Any]:
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=_normalize_chest_xray_label,
        class_names=CHEST_XRAY_CLASS_NAMES,
        task_name="chest_xray_classification",
    )
    return {
        "tool_name": "classify_chest_xray_image",
        "image_name": image_name,
        "predicted_label": label,
    }


def format_generate_ultrasound_report(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    if parsed is None:
        raise ValueError("ultrasound_report_generation VLM output is empty")
    if not isinstance(parsed, str):
        raise ValueError(f"ultrasound_report_generation expected report text; got: {parsed!r}")
    report_text = parsed.strip()
    if not report_text:
        raise ValueError("ultrasound_report_generation VLM output is empty")
    return {"tool_name": "generate_ultrasound_report", "report_text": report_text}


def format_amniotic_fluid_volume(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    label = _classification_label_from_parsed(
        parsed,
        normalize_label=lambda value: str(value) if value in AMNIOTIC_FLUID_CLASS_NAMES else None,
        class_names=AMNIOTIC_FLUID_CLASS_NAMES,
        task_name="amniotic_fluid_volume",
    )
    return {"tool_name": "amniotic_fluid_volume", "label": label}


def _required_boolean(parsed: Any, field: str, task_name: str) -> bool:
    if not isinstance(parsed, dict) or type(parsed.get(field)) is not bool:
        raise ValueError(f"{task_name} VLM output must contain boolean field {field}; got: {parsed!r}")
    return bool(parsed[field])


def format_umbilical_cord_abnormality(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    return {
        "tool_name": "umbilical_cord_abnormality",
        "nuchal_cord": _required_boolean(parsed, "nuchal_cord", "umbilical_cord_abnormality"),
        "abnormal_insertion": _required_boolean(parsed, "abnormal_insertion", "umbilical_cord_abnormality"),
    }


def format_postpartum_hemorrhage_risk(parsed: dict[str, Any] | str | None) -> dict[str, Any]:
    return {
        "tool_name": "postpartum_hemorrhage_risk",
        "blood_loss_ge_1000ml": _required_boolean(parsed, "blood_loss_ge_1000ml", "postpartum_hemorrhage_risk"),
    }


def _head_circumference_geometry_from_parsed(parsed: dict[str, Any], pixel_size_mm: float) -> dict[str, float]:
    if pixel_size_mm <= 0:
        raise ValueError(f"pixel_size_mm must be positive, got {pixel_size_mm}")
    geometry: dict[str, float] = {}
    for api_key, aliases in HEAD_CIRCUMFERENCE_MM_GEOMETRY_KEYS.items():
        raw = _first_present(parsed, aliases)
        if raw is not None:
            geometry[api_key] = _to_finite_float(raw, non_negative=api_key.startswith("semi_axes"))
    if len(geometry) == len(HEAD_CIRCUMFERENCE_MM_GEOMETRY_KEYS):
        return geometry

    for px_key, aliases in HEAD_CIRCUMFERENCE_PX_KEYS.items():
        raw = _first_present(parsed, aliases)
        if raw is None:
            continue
        mm_key = px_key.replace("_px", "_mm").replace("semi_axis", "semi_axes")
        geometry[mm_key] = _to_finite_float(raw, non_negative=mm_key.startswith("semi_axes")) * pixel_size_mm

    missing = [key for key in HEAD_CIRCUMFERENCE_MM_GEOMETRY_KEYS if key not in geometry]
    if missing:
        raise ValueError(f"head_circumference_measurement VLM output is missing fields {missing}; got: {parsed!r}")
    return geometry


def _head_circumference_angle_rad(parsed: dict[str, Any]) -> float:
    angle_rad = _first_present(parsed, HEAD_CIRCUMFERENCE_ANGLE_RAD_KEYS)
    if angle_rad is not None:
        return _to_finite_float(angle_rad)
    angle_deg = _first_present(parsed, HEAD_CIRCUMFERENCE_ANGLE_KEYS)
    if angle_deg is not None:
        return math.radians(_to_finite_float(angle_deg))
    raise ValueError(f"head_circumference_measurement VLM output must include angle_deg or angle_rad; got: {parsed!r}")


def format_measure_fetal_head_circumference(
    parsed: dict[str, Any] | str | None,
    *,
    pixel_size_mm: float,
    annotation_image_url: str | None = None,
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError(f"head_circumference_measurement VLM output must be a JSON object; got: {parsed!r}")
    head_circumference_raw = _first_present(parsed, HEAD_CIRCUMFERENCE_MM_KEYS)
    if head_circumference_raw is None:
        raise ValueError(f"head_circumference_measurement VLM output must include head_circumference_mm; got: {parsed!r}")
    geometry = _head_circumference_geometry_from_parsed(parsed, pixel_size_mm)
    geometry["angle_rad"] = _head_circumference_angle_rad(parsed)
    return {
        "tool_name": "measure_fetal_head_circumference",
        "annotation_image_url": annotation_image_url,
        "head_circumference_mm": _to_finite_float(head_circumference_raw, non_negative=True),
        "geometry": geometry,
    }


def _nutrition_values_from_parsed(parsed: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    missing: list[str] = []
    for api_field in NUTRITION_API_FIELDS:
        raw = _first_present(parsed, NUTRITION_FIELD_ALIASES[api_field])
        if raw is None:
            missing.append(api_field)
            continue
        values[api_field] = _to_finite_float(raw, non_negative=True)
    if missing:
        raise ValueError(f"nutrition_estimation VLM output is missing fields {missing}; got: {parsed!r}")
    return values


def format_estimate_food_nutrition_from_image(
    parsed: dict[str, Any] | str | None,
    *,
    dish_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError(f"nutrition_estimation VLM output must be a JSON object; got: {parsed!r}")
    return {
        "tool_name": "estimate_food_nutrition_from_image",
        "dish_id": dish_id,
        "predicted_values": _nutrition_values_from_parsed(parsed),
        "units": dict(NUTRITION_UNITS),
    }


def _clamp_unit_interval(value: Any) -> float:
    return max(0.0, min(1.0, _to_finite_float(value)))


def _normalize_placenta_mri_type(raw: Any) -> str | None:
    if raw is None:
        return None
    label = str(raw).strip()
    if not label:
        return None
    if label in PLACENTA_MRI_TYPE_NAMES:
        return label
    if label in PLACENTA_MRI_TYPE_ALIASES:
        return PLACENTA_MRI_TYPE_ALIASES[label]
    for candidate in PLACENTA_MRI_TYPE_NAMES:
        if candidate in label or label in candidate:
            return candidate
    return None


def _placenta_type_probabilities_from_parsed(parsed: dict[str, Any], placenta_type: str) -> dict[str, float]:
    raw_probs = parsed.get("placenta_type_probabilities")
    if isinstance(raw_probs, dict) and raw_probs:
        probabilities = {
            name: _clamp_unit_interval(raw_probs[name]) for name in PLACENTA_MRI_TYPE_NAMES if name in raw_probs
        }
        if probabilities:
            return probabilities
    return _one_hot_class_probabilities(placenta_type, PLACENTA_MRI_TYPE_NAMES)


def format_analyze_placenta_mri_phenotype(
    parsed: dict[str, Any] | str | None,
    *,
    modality_id: str | None = None,
    accno: str | None = None,
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError(f"mri_report_generation VLM output must be a JSON object; got: {parsed!r}")
    placenta_type = _normalize_placenta_mri_type(parsed.get("placenta_type"))
    if placenta_type is None:
        raise ValueError(
            f"mri_report_generation VLM output must include placenta_type in {PLACENTA_MRI_TYPE_NAMES}; got: {parsed!r}"
        )
    risk_values: dict[str, float] = {}
    missing_risks: list[str] = []
    for api_field in PLACENTA_MRI_RISK_FIELDS:
        raw = _first_present(parsed, PLACENTA_MRI_RISK_ALIASES[api_field])
        if raw is None:
            missing_risks.append(api_field)
            continue
        risk_values[api_field] = _clamp_unit_interval(raw)
    if missing_risks:
        raise ValueError(f"mri_report_generation VLM output is missing risk fields {missing_risks}; got: {parsed!r}")
    return {
        "tool_name": "analyze_placenta_mri_phenotype",
        "modality_id": modality_id,
        "accno": accno,
        "placenta_type": placenta_type,
        "placenta_type_probabilities": _placenta_type_probabilities_from_parsed(parsed, placenta_type),
        "implant_probability": risk_values["implant_probability"],
        "hemorrhage_probability": risk_values["hemorrhage_probability"],
        "myoma_probability": risk_values["myoma_probability"],
    }


def merge_analyze_placenta_mri_phenotype(
    phenotype: dict[str, Any],
    *,
    report_text: str | None = None,
    report_error: str | None = None,
) -> dict[str, Any]:
    merged = dict(phenotype)
    merged["tool_name"] = "analyze_placenta_mri_phenotype"
    if report_text:
        merged["report_text"] = report_text.strip()
    if report_error:
        merged["report_error"] = report_error
    return merged
