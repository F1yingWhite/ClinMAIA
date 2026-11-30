from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

from .lab_indexer import build_lab_index

MAX_CHUNK_CHARS = 14000
MAX_VALUE_CHARS = 1200
MAX_LIST_ITEMS = 40
PROMPT_MAX_DICT_KEYS = 15
PROMPT_MAX_LIST_ITEMS = 6
PROMPT_MAX_STRING_CHARS = 500


EVIDENCE_KEYS = (
    "patient",
    "pregnancy",
    "vitals",
    "labs",
    "images",
    "time_series",
    "ctg",
    "drugs",
    "reports",
    "screening",
    "delivery",
    "postpartum",
    "neonate",
    "measurements",
    "text",
    "source_paths",
    "missing_or_uncertain",
)

SKIP_LLM_EXTRACTION_KEYS = {
    "momLabTestInfo",
    "newbornFamilyLabTest",
}


def _empty_evidence() -> dict[str, Any]:
    return {
        "patient": {},
        "pregnancy": {},
        "vitals": {},
        "labs": {},
        "images": {},
        "time_series": {},
        "ctg": {},
        "drugs": [],
        "reports": {},
        "screening": {},
        "delivery": {},
        "postpartum": {},
        "neonate": {},
        "measurements": {},
        "text": {},
        "source_paths": {},
        "missing_or_uncertain": [],
    }


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        items: list[str] = []
        for item in value:
            items.extend(_string_list(item))
        return items
    return []


def _dicom_urls(value: Any) -> list[str]:
    urls: list[str] = []
    for item in _string_list(value):
        lowered = item.lower()
        if ".dcm" in lowered or "%2edcm" in lowered or "dicom" in lowered:
            urls.append(item)
    return list(dict.fromkeys(urls))


def _dicom_series_modality(data: dict[str, Any], urls: list[str]) -> str:
    modality_code = (
        str(data.get("modality_id") or data.get("modality") or data.get("dicom_modality") or "").strip().upper()
    )
    if modality_code in {"MR", "MRI"}:
        return "mri"
    if modality_code in {"US", "ULTRASOUND"}:
        return "ultrasound"

    mri = data.get("mri") if isinstance(data.get("mri"), dict) else {}
    ultrasound = data.get("ultrasound") if isinstance(data.get("ultrasound"), dict) else {}
    has_mri_fields = bool(data.get("mri_image_url") or data.get("mri_montage_image_url") or mri)
    has_ultrasound_fields = bool(
        data.get("ultrasound_image_url") or data.get("ultrasound_montage_image_url") or ultrasound
    )
    if has_mri_fields and not has_ultrasound_fields:
        return "mri"
    if has_ultrasound_fields and not has_mri_fields:
        return "ultrasound"

    source_text = json.dumps(
        {
            "source_task": data.get("source_task"),
            "text": data.get("text"),
            "evaluation_hint": data.get("evaluation_hint"),
        },
        ensure_ascii=False,
        default=str,
    ).lower()
    if "mri" in source_text or "磁共振" in source_text:
        return "mri"
    if "ultrasound" in source_text or "超声" in source_text:
        return "ultrasound"

    for url in urls[:3]:
        try:
            import importlib
            from pathlib import Path
            from urllib.parse import unquote, urlparse

            pydicom = importlib.import_module("pydicom")

            parsed = urlparse(url)
            if parsed.scheme not in {"", "file"}:
                continue
            path = Path(unquote(parsed.path if parsed.scheme == "file" else url))
            if not path.is_file():
                continue
            dataset = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            dicom_modality = str(getattr(dataset, "Modality", "")).strip().upper()
            if dicom_modality == "MR":
                return "mri"
            if dicom_modality == "US":
                return "ultrasound"
        except Exception:
            continue
    return ""


def _compact_value(value: Any, *, max_value_chars: int = MAX_VALUE_CHARS) -> Any:
    if isinstance(value, dict):
        compacted = {str(key): _compact_value(item) for key, item in value.items()}
        return {key: item for key, item in compacted.items() if not _is_empty(item)}
    if isinstance(value, list):
        return [_compact_value(item) for item in value[-MAX_LIST_ITEMS:]]
    if isinstance(value, str) and len(value) > max_value_chars:
        return value[:max_value_chars] + "...[truncated]"
    return value


def compact_evidence_for_prompt(value: Any) -> Any:
    if isinstance(value, dict):
        compacted: dict[str, Any] = {}
        items = list(value.items())
        items = [(key, item) for key, item in items if str(key) not in {"raw", "raw_maternal", "raw_neonatal"}]
        for key, item in items[:PROMPT_MAX_DICT_KEYS]:
            compacted[str(key)] = compact_evidence_for_prompt(item)
        if len(items) > PROMPT_MAX_DICT_KEYS:
            compacted["_omitted_keys_count"] = len(items) - PROMPT_MAX_DICT_KEYS
            compacted["_omitted_key_names"] = [
                str(key) for key, _ in items[PROMPT_MAX_DICT_KEYS : PROMPT_MAX_DICT_KEYS + 30]
            ]
        return {key: item for key, item in compacted.items() if not _is_empty(item)}
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value) and len(value) <= 16:
            return value
        compacted_list = [compact_evidence_for_prompt(item) for item in value[-PROMPT_MAX_LIST_ITEMS:]]
        return compacted_list
    if isinstance(value, str) and len(value) > PROMPT_MAX_STRING_CHARS:
        return value[:PROMPT_MAX_STRING_CHARS] + "...[truncated]"
    return value


def compact_seed_for_extraction(seed: dict[str, Any]) -> dict[str, Any]:
    return dict(
        compact_evidence_for_prompt(
            {
                "patient": seed.get("patient", {}),
                "pregnancy": seed.get("pregnancy", {}),
                "text": seed.get("text", {}),
            }
        )
    )


def _json_chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _split_large_value(path: str, value: Any) -> list[dict[str, Any]]:
    compact = _compact_value(value)
    if _json_chars(compact) <= MAX_CHUNK_CHARS:
        return [{"path": path, "value": compact}]

    if isinstance(compact, dict):
        chunks: list[dict[str, Any]] = []
        current: dict[str, Any] = {}
        for key, item in compact.items():
            item_path = f"{path}.{key}" if path else str(key)
            if _json_chars(item) > MAX_CHUNK_CHARS:
                if current:
                    chunks.append({"path": path, "value": current})
                    current = {}
                chunks.extend(_split_large_value(item_path, item))
                continue
            candidate = {**current, key: item}
            if current and _json_chars(candidate) > MAX_CHUNK_CHARS:
                chunks.append({"path": path, "value": current})
                current = {key: item}
            else:
                current = candidate
        if current:
            chunks.append({"path": path, "value": current})
        return chunks

    if isinstance(compact, list):
        chunks = []
        current_list: list[Any] = []
        for index, item in enumerate(compact):
            item_path = f"{path}.{index}" if path else str(index)
            if _json_chars(item) > MAX_CHUNK_CHARS:
                if current_list:
                    chunks.append({"path": path, "value": current_list})
                    current_list = []
                chunks.extend(_split_large_value(item_path, item))
                continue
            list_candidate = current_list + [item]
            if current_list and _json_chars(list_candidate) > MAX_CHUNK_CHARS:
                chunks.append({"path": path, "value": current_list})
                current_list = [item]
            else:
                current_list = list_candidate
        if current_list:
            chunks.append({"path": path, "value": current_list})
        return chunks

    return [{"path": path, "value": compact}]


def _top_level_chunks(user_data: dict[str, Any]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for key, value in user_data.items():
        if key in SKIP_LLM_EXTRACTION_KEYS:
            continue
        compact_value = _compact_value(value)
        if _json_chars(compact_value) > MAX_CHUNK_CHARS:
            if current:
                chunks.append({"path": "$", "value": current})
                current = {}
            chunks.extend(_split_large_value(str(key), value))
            continue
        candidate = {**current, key: compact_value}
        if current and _json_chars(candidate) > MAX_CHUNK_CHARS:
            chunks.append({"path": "$", "value": current})
            current = {key: compact_value}
        else:
            current = candidate
    if current:
        chunks.append({"path": "$", "value": current})
    return chunks or [{"path": "$", "value": {}}]


def _set_if_present(target: dict[str, Any], key: str, value: Any) -> None:
    if not _is_empty(value):
        target[key] = value


def _find_first(data: Any, names: set[str]) -> Any:
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() in names and not _is_empty(value):
                return value
        for value in data.values():
            found = _find_first(value, names)
            if not _is_empty(found):
                return found
    if isinstance(data, list):
        for item in data:
            found = _find_first(item, names)
            if not _is_empty(found):
                return found
    return None


RELATIVE_TIME_ANCHOR = datetime(2000, 1, 1, tzinfo=UTC)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value).strip())
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _relative_hour_to_iso(value: Any) -> str:
    hours = _number(value)
    if hours is None:
        return ""
    timestamp = RELATIVE_TIME_ANCHOR + timedelta(hours=hours)
    return timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_abnormal_flag(value: Any) -> str:
    if value in (None, "", 0, "0", False):
        return ""
    if value in (1, "1", True):
        return "abnormal"
    return str(value)


def _normalize_flat_lab_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    records: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict) or _is_empty(item.get("item_name")):
            continue
        result = item.get("result_num")
        if result is None or result == "":
            result = item.get("result_text")
        if result is None or result == "":
            result = item.get("result") if item.get("result") not in (None, "") else item.get("value")
        if result is None or result == "":
            continue
        normalized = {
            "report_name": item.get("panel_name") or "test_data_labs",
            "item_code": item.get("item_code"),
            "item_name": item.get("item_name"),
            "result": result,
            "unit": item.get("unit"),
            "reference_range": item.get("reference_range"),
            "abnormal_flag": _normalize_abnormal_flag(
                item.get("high_low_flag") or item.get("abnormal_flag") or item.get("flag")
            ),
            "report_time": (
                item.get("report_time")
                or item.get("observed_at")
                or item.get("time")
                or item.get("timestamp")
                or item.get("date")
                or _relative_hour_to_iso(item.get("hours_from_anchor"))
            ),
            "subject": item.get("subject") or item.get("subject_type") or item.get("patient_type"),
            "source_ref": item.get("source_ref"),
            "time_basis": (
                "relative_anchor"
                if item.get("hours_from_anchor") is not None
                and not any(item.get(k) for k in ("report_time", "observed_at", "time", "timestamp", "date"))
                else "recorded"
            ),
            "hours_from_anchor": item.get("hours_from_anchor"),
        }
        records.append({key: item_value for key, item_value in normalized.items() if item_value not in (None, "")})
    return records


def _vital_channel(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "sbp": {"sbp", "systolic", "systolic blood pressure", "收缩压"},
        "dbp": {"dbp", "diastolic", "diastolic blood pressure", "舒张压"},
        "pulse": {"pulse", "heart_rate", "heart rate", "hr", "脉搏", "心率"},
        "respiration": {"respiration", "respiratory_rate", "respiratory rate", "rr", "呼吸"},
        "temperature": {"temperature", "temp", "体温"},
    }
    for channel, names in aliases.items():
        if text in names:
            return channel
    return ""


def _parse_blood_pressure(value: Any) -> tuple[float, float] | None:
    match = re.search(r"(\d{2,3}(?:\.\d+)?)\s*[/／]\s*(\d{2,3}(?:\.\d+)?)", str(value or ""))
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _normalize_flat_vitals(value: Any) -> dict[str, Any]:
    if not isinstance(value, list):
        return {}
    rows: dict[float, dict[str, Any]] = {}
    normalized_records: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        hour = _number(item.get("hours_from_anchor"))
        if hour is None:
            continue
        channel = _vital_channel(item.get("vital_type"))
        parsed_bp = (
            _parse_blood_pressure(item.get("value")) if str(item.get("vital_type") or "").strip() == "血压" else None
        )
        numeric_value = _number(item.get("value"))
        if not channel and parsed_bp is None:
            continue
        row = rows.setdefault(hour, {"hours_from_anchor": hour, "time": _relative_hour_to_iso(hour)})
        record = {
            "hours_from_anchor": hour,
            "time": row["time"],
            "vital_type": item.get("vital_type"),
            "value": item.get("value"),
            "unit": item.get("unit"),
        }
        normalized_records.append(
            {key: item_value for key, item_value in record.items() if item_value not in (None, "")}
        )
        if parsed_bp is not None:
            row["sbp"], row["dbp"] = parsed_bp
        elif channel and numeric_value is not None:
            row[channel] = numeric_value

    ordered_rows = [rows[key] for key in sorted(rows)]
    blood_pressure_rows = [row for row in ordered_rows if "sbp" in row and "dbp" in row]
    complete_rows = [row for row in ordered_rows if all(key in row for key in ("sbp", "dbp", "pulse"))]
    result: dict[str, Any] = {"records": normalized_records, "sequence_rows": ordered_rows}
    if blood_pressure_rows:
        result["blood_pressure"] = {
            "times": [row["time"] for row in blood_pressure_rows],
            "sbp": [row["sbp"] for row in blood_pressure_rows],
            "dbp": [row["dbp"] for row in blood_pressure_rows],
        }
    if complete_rows:
        result.update(
            {
                "vital_times": [row["time"] for row in complete_rows],
                "sbp_values": [row["sbp"] for row in complete_rows],
                "dbp_values": [row["dbp"] for row in complete_rows],
                "pulse_values": [row["pulse"] for row in complete_rows],
                "respiration_values": [row.get("respiration") for row in complete_rows],
                "sequence": [[row["hours_from_anchor"], row["sbp"], row["dbp"], row["pulse"]] for row in complete_rows],
            }
        )
    return {key: item for key, item in result.items() if not _is_empty(item)}


def _diagnosis_text(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    texts = [str(item.get("text")) for item in value if isinstance(item, dict) and item.get("text")]
    return "；".join(dict.fromkeys(texts))


def build_deterministic_evidence(user_data: dict[str, Any]) -> dict[str, Any]:
    evidence = _empty_evidence()
    data = user_data or {}

    patient = evidence["patient"]
    patient_profile = data.get("patient_profile")
    if isinstance(patient_profile, dict):
        patient.update(patient_profile)
    if isinstance(data.get("patientInfo"), dict):
        patient.update(data["patientInfo"])
    if isinstance(data.get("momPatientInfo"), dict):
        mom_patient = data["momPatientInfo"]
        patient.update(mom_patient)
        _set_if_present(patient, "patient_id", mom_patient.get("medicalRecordNo"))
        _set_if_present(patient, "age", mom_patient.get("age"))
        _set_if_present(patient, "sex", "female")
    for key in ("patient_id", "age", "sex", "country", "birth_weight"):
        _set_if_present(patient, key, data.get(key))
    _set_if_present(patient, "history", data.get("medical_history_text"))
    _set_if_present(patient, "blood_type_abo", data.get("maternal_blood_type_abo"))
    _set_if_present(patient, "rh", data.get("maternal_rh"))

    pregnancy = evidence["pregnancy"]
    if isinstance(patient_profile, dict):
        _set_if_present(pregnancy, "gestational_age", patient_profile.get("gestational_age"))
        _set_if_present(pregnancy, "gravida", patient_profile.get("gravidity"))
        _set_if_present(pregnancy, "para", patient_profile.get("parity"))
        _set_if_present(pregnancy, "singleton", patient_profile.get("singleton"))
    for key in ("gestational_age_weeks", "gestational_weeks", "gestational_age", "gestational_stage"):
        _set_if_present(pregnancy, key, data.get(key))
    if isinstance(data.get("menstrual_and_obstetric_history"), dict):
        pregnancy.update(data["menstrual_and_obstetric_history"])
    if isinstance(data.get("momPatientInfo"), dict):
        mom_patient = data["momPatientInfo"]
        _set_if_present(pregnancy, "gestational_age_weeks", mom_patient.get("gestationalWeeks"))
        _set_if_present(pregnancy, "gravida", mom_patient.get("gravidity"))
        _set_if_present(pregnancy, "para", mom_patient.get("parity"))

    labs = evidence["labs"]
    lab_sections: dict[str, Any] = {}
    for key in ("lab", "labs"):
        if isinstance(data.get(key), dict):
            labs.update(data[key])
            lab_sections[key] = data[key]
    if isinstance(data.get("momLabTestInfo"), dict):
        lab_sections["maternal"] = data["momLabTestInfo"]
    if isinstance(data.get("newbornFamilyLabTest"), dict):
        lab_sections["neonatal"] = data["newbornFamilyLabTest"]
    flat_lab_records = _normalize_flat_lab_records(data.get("labs"))
    if flat_lab_records:
        labs["records"] = flat_lab_records
        lab_sections["test_data"] = flat_lab_records
    if lab_sections:
        lab_payload = build_lab_index(lab_sections)
        labs["raw"] = lab_payload["raw"]
        labs["index"] = lab_payload["index"]
        labs["index_prompt"] = lab_payload["index_prompt"]
        labs["total_reports"] = lab_payload["total_reports"]
        evidence["reports"]["lab_index"] = lab_payload["index_prompt"]
    _set_if_present(labs, "records", data.get("records"))
    _set_if_present(
        labs,
        "ogtt",
        {
            "fasting": data.get("ogtt_0h_mmol_l"),
            "one_hour": data.get("ogtt_1h_mmol_l"),
            "two_hour": data.get("ogtt_2h_mmol_l"),
            "three_hour": data.get("ogtt_3h_mmol_l"),
        },
    )
    _set_if_present(labs, "glucose", data.get("glucose_tests"))
    for key in ("hcg", "progesterone", "estradiol", "thyroid_function"):
        _set_if_present(labs, key, data.get(key))
    if isinstance(data.get("records"), list):
        evidence["reports"]["lab"] = data["records"]

    images = evidence["images"]
    raw_nutrition = data.get("nutrition")
    nutrition: dict[str, Any] = raw_nutrition if isinstance(raw_nutrition, dict) else {}
    raw_neonate = data.get("neonate")
    neonate: dict[str, Any] = raw_neonate if isinstance(raw_neonate, dict) else {}
    raw_ultrasound = data.get("ultrasound")
    ultrasound: dict[str, Any] = raw_ultrasound if isinstance(raw_ultrasound, dict) else {}
    raw_imaging = data.get("imaging")
    imaging: dict[str, Any] = raw_imaging if isinstance(raw_imaging, dict) else {}
    raw_mri = data.get("mri")
    mri: dict[str, Any] = raw_mri if isinstance(raw_mri, dict) else {}

    generic_dicom_series = _dicom_urls(data.get("dicom_series_urls"))
    generic_dicom_modality = _dicom_series_modality(data, generic_dicom_series)
    ultrasound_dicom_series = _dicom_urls(data.get("ultrasound_dicom_series_urls"))
    if generic_dicom_modality == "ultrasound":
        ultrasound_dicom_series = generic_dicom_series
    mri_images = (
        _dicom_urls(mri.get("dicom_series_urls") or mri.get("dicomUrls"))
        or data.get("mri_image_url")
        or data.get("mri_montage_image_url")
        or mri.get("image_url")
        or mri.get("mri_montage_image_url")
    )
    if generic_dicom_modality == "mri":
        mri_images = generic_dicom_series
    if generic_dicom_series and not generic_dicom_modality:
        evidence["missing_or_uncertain"].append("dicom_series_modality")

    _set_if_present(images, "ultrasound", data.get("ultrasound_image_url"))
    _set_if_present(
        images,
        "ultrasound_montage",
        data.get("ultrasound_montage_image_url")
        or ultrasound.get("ultrasound_montage_image_url")
        or ultrasound.get("montage_image_url")
        or imaging.get("ultrasound_montage_image_url")
        or imaging.get("montage_image_url"),
    )
    _set_if_present(images, "ultrasound_dicom", data.get("dicom_image_url") or data.get("ultrasound_dicom_url"))
    _set_if_present(images, "ultrasound_dicom_series", ultrasound_dicom_series)
    _set_if_present(images, "cervical_ultrasound", data.get("cervical_image_url"))
    _set_if_present(images, "mri", mri_images)
    _set_if_present(images, "annotation", data.get("annotation_image_url"))
    _set_if_present(images, "fundus", data.get("fundus_image_url"))
    _set_if_present(images, "meal", data.get("meal_image_url"))
    _set_if_present(
        images,
        "food",
        data.get("food_image_url")
        or nutrition.get("food_image_url")
        or nutrition.get("meal_image_url")
        or nutrition.get("image_url"),
    )
    _set_if_present(
        images,
        "chest_xray",
        data.get("chest_xray_image_url") or neonate.get("chest_xray_image_url") or neonate.get("image_url"),
    )
    if isinstance(data.get("intrauterinePlacentaMri"), dict):
        mri = data["intrauterinePlacentaMri"]
        _set_if_present(images, "mri", mri.get("dicomUrls") or mri.get("imagePath"))
        evidence["reports"]["mri"] = {
            "examItem": mri.get("examItem"),
            "studyResult": mri.get("studyResult"),
            "diagResult": mri.get("diagResult"),
            "reportDt": mri.get("reportDt"),
        }
    if isinstance(data.get("intrauterineUltrasound"), dict):
        ultrasound = data["intrauterineUltrasound"]
        ultrasound_files = ultrasound.get("ultrasoundFiles")
        _set_if_present(images, "ultrasound", ultrasound_files or ultrasound.get("imagePath"))
        dicom_urls = _dicom_urls(ultrasound_files)
        if dicom_urls:
            _set_if_present(images, "ultrasound_dicom", dicom_urls[0])
            _set_if_present(images, "ultrasound_dicom_series", dicom_urls)
        evidence["reports"]["ultrasound"] = {
            "examItem": ultrasound.get("examinationItem"),
            "measurementFindings": ultrasound.get("measurementFindings"),
            "examFindings": ultrasound.get("examFindings"),
            "examConclusion": ultrasound.get("examConclusion"),
            "examTime": ultrasound.get("examTime"),
        }
    if isinstance(data.get("prenatalImaging"), list) and data["prenatalImaging"]:
        _set_if_present(images, "prenatal", data["prenatalImaging"])
        evidence["reports"]["prenatal_imaging"] = data["prenatalImaging"]
    if isinstance(data.get("newbornFamilyUltrasound"), list) and data["newbornFamilyUltrasound"]:
        _set_if_present(images, "neonatal_ultrasound", data["newbornFamilyUltrasound"])

    measurements = evidence["measurements"]
    _set_if_present(measurements, "pixel_size_mm", data.get("pixel_size_mm"))

    time_series = evidence["time_series"]
    _set_if_present(time_series, "sequence", data.get("sequence"))
    _set_if_present(time_series, "fetal_growth", data.get("sequence"))
    _set_if_present(time_series, "umbilical_artery", data.get("sequence"))
    _set_if_present(
        time_series,
        "cervical_dilation",
        {
            "times": data.get("cervical_dilation_times") or data.get("sequence_times"),
            "values": data.get("cervical_dilation_values") or data.get("sequence_values"),
        },
    )
    _set_if_present(
        time_series,
        "bleeding",
        {
            "times": data.get("bleeding_times"),
            "values": data.get("bleeding_values"),
        },
    )
    _set_if_present(
        time_series,
        "vitals",
        {
            "times": data.get("vital_times"),
            "sbp": data.get("sbp_values"),
            "dbp": data.get("dbp_values"),
            "pulse": data.get("pulse_values"),
            "respiration": data.get("respiration_values"),
        },
    )
    flat_vitals = _normalize_flat_vitals(data.get("vitals"))
    if flat_vitals:
        time_series["vitals"] = flat_vitals
    _set_if_present(time_series, "glucose", data.get("glucose_tests"))
    _set_if_present(
        time_series,
        "ctg",
        {
            "fhr_sequence": data.get("fhr_sequence"),
            "toco_sequence": data.get("toco_sequence"),
            "start_time": data.get("ctg_start_time"),
            "features": data.get("ctg_text_features"),
        },
    )
    if not _is_empty(time_series.get("ctg")):
        evidence["ctg"] = deepcopy(time_series["ctg"])
    if isinstance(data.get("momDetectionRecord"), dict):
        detection = data["momDetectionRecord"]
        sequence_data = detection.get("sequenceData")
        event_data = detection.get("eventData")
        _set_if_present(time_series, "vitals", sequence_data)
        _set_if_present(time_series, "events", event_data)
    if isinstance(data.get("laborDecisionCesareanBp"), list) and data["laborDecisionCesareanBp"]:
        bp_record = data["laborDecisionCesareanBp"][0]
        if isinstance(bp_record, dict):
            _set_if_present(
                time_series,
                "cesarean_bp",
                {
                    "times": bp_record.get("times"),
                    "sbp": bp_record.get("sbp"),
                    "dbp": bp_record.get("dbp"),
                },
            )

    vitals = evidence["vitals"]
    if flat_vitals:
        vitals.update(flat_vitals)
    _set_if_present(
        vitals,
        "blood_pressure",
        {
            "sbp": data.get("sbp_values"),
            "dbp": data.get("dbp_values"),
        },
    )
    _set_if_present(vitals, "stream_text", data.get("maternal_vitals_stream_text"))
    _set_if_present(vitals, "visits", data.get("visits"))
    if isinstance(data.get("momDetectionRecord"), dict):
        sequence_data = data["momDetectionRecord"].get("sequenceData")
        if isinstance(sequence_data, dict):
            _set_if_present(
                vitals,
                "blood_pressure",
                {
                    "sbp": sequence_data.get("收缩压"),
                    "dbp": sequence_data.get("舒张压"),
                },
            )
            _set_if_present(vitals, "sequence", sequence_data)
    if isinstance(data.get("laborDecisionCesareanBp"), list) and data["laborDecisionCesareanBp"]:
        bp_record = data["laborDecisionCesareanBp"][0]
        if isinstance(bp_record, dict):
            _set_if_present(
                vitals,
                "cesarean_bp",
                {
                    "times": bp_record.get("times"),
                    "sbp": bp_record.get("sbp"),
                    "dbp": bp_record.get("dbp"),
                },
            )

    if isinstance(data.get("exams"), list) and data["exams"]:
        evidence["reports"]["exams"] = data["exams"]

    _set_if_present(evidence, "drugs", data.get("drug_names"))
    if _is_empty(evidence["drugs"]) and isinstance(data.get("medications"), list):
        medication_names = [
            item.get("drug_name") for item in data["medications"] if isinstance(item, dict) and item.get("drug_name")
        ]
        _set_if_present(evidence, "drugs", list(dict.fromkeys(medication_names)))
    if isinstance(data.get("momMedicationInfo"), list):
        drug_names = [
            item.get("orderName")
            for item in data["momMedicationInfo"]
            if isinstance(item, dict) and item.get("orderName")
        ]
        _set_if_present(evidence, "drugs", drug_names)
    _set_if_present(evidence["reports"], "genetic", data.get("diagnostic_pdf_urls"))
    _set_if_present(evidence["screening"], "genetic", data.get("screening"))

    delivery = evidence["delivery"]
    _set_if_present(delivery, "events", data.get("intrapartum_events"))
    _set_if_present(delivery, "note", data.get("intrapartum_clinical_note"))
    _set_if_present(delivery, "clinical_event_text", data.get("clinical_event_text"))
    _set_if_present(delivery, "bleeding", data.get("bleeding_values"))
    _set_if_present(delivery, "static_features", data.get("static_features"))
    if isinstance(data.get("laborDecisionDeliveryInfo"), list) and data["laborDecisionDeliveryInfo"]:
        delivery["records"] = data["laborDecisionDeliveryInfo"]
        first_delivery = data["laborDecisionDeliveryInfo"][0]
        if isinstance(first_delivery, dict):
            _set_if_present(delivery, "outcome", first_delivery.get("deliveryOutcome"))
            _set_if_present(
                delivery, "bleeding", first_delivery.get("postpartumHemorrhage") or first_delivery.get("bleedingVolume")
            )
            _set_if_present(
                neonate := evidence["neonate"],
                "birth_weight",
                first_delivery.get("weight") or first_delivery.get("babyWeight"),
            )
            _set_if_present(neonate, "apgar_1", first_delivery.get("arp1Score"))
            _set_if_present(neonate, "apgar_5", first_delivery.get("arp5Score"))

    postpartum = evidence["postpartum"]
    if isinstance(data.get("postpartum"), dict):
        postpartum.update(data["postpartum"])
    _set_if_present(postpartum, "bleeding", data.get("bleeding_values"))
    if isinstance(postpartum.get("breastfeeding_observation"), dict):
        postpartum["breastfeeding"] = postpartum["breastfeeding_observation"]

    neonate = evidence["neonate"]
    for key in ("age_days", "target_age_days", "birth_weight", "sex"):
        _set_if_present(neonate, key, data.get(key))
    _set_if_present(neonate, "bilirubin", data.get("bilirubin_values"))
    _set_if_present(
        neonate,
        "growth",
        {
            "weight_values": data.get("weight_values"),
            "length_height_values": data.get("length_height_values"),
            "head_circumference_values": data.get("head_circumference_values"),
        },
    )
    _set_if_present(neonate, "blood_type_abo", data.get("neonate_blood_type_abo"))
    _set_if_present(neonate, "rh", data.get("neonate_rh"))
    if isinstance(data.get("newbornFamilyTreatment"), list):
        neonate["treatment"] = data["newbornFamilyTreatment"]

    text = evidence["text"]
    for key in (
        "note",
        "notes",
        "chief_concern",
        "chief_complaint",
        "admission_main_diagnosis",
        "present_illness_and_surgical_history",
        "medical_history_text",
        "clinical_high_risk_factors_text",
        "clinical_event_text",
        "intrapartum_clinical_note",
        "input_text",
    ):
        _set_if_present(text, key, data.get(key))
    _set_if_present(text, "admission_diagnoses", _diagnosis_text(data.get("admission_diagnoses")))
    _set_if_present(text, "other_pre_anchor_diagnoses", _diagnosis_text(data.get("other_pre_anchor_diagnoses")))
    if isinstance(data.get("momPatientInfo"), dict):
        mom_patient = data["momPatientInfo"]
        for key in (
            "admissionPrimaryDiagnosis",
            "admissionSecondaryDiagnosis",
            "dischargePrimaryDiagnosis",
            "dischargeSecondaryDiagnosis",
            "newbornPrimaryDiagnosis",
            "newbornSecondaryDiagnosis",
        ):
            _set_if_present(text, key, mom_patient.get(key))
        _set_if_present(text, "chief_complaint", mom_patient.get("chiefComplaint"))
        _set_if_present(text, "menstrual_history", mom_patient.get("menstrualHistory"))
        _set_if_present(text, "obstetric_history", mom_patient.get("maritalReproductiveHistory"))
        _set_if_present(text, "present_illness_history", mom_patient.get("presentIllnessHistory"))
        _set_if_present(text, "past_history", mom_patient.get("pastHistory"))
        _set_if_present(text, "surgical_history", mom_patient.get("surgicalHistory"))
        _set_if_present(text, "diagnosis_info", mom_patient.get("diagnosisInfo"))
    if isinstance(data.get("intrauterinePlacentalPathology"), list):
        _set_if_present(text, "placental_pathology", data["intrauterinePlacentalPathology"])
    if isinstance(data.get("clinical_context"), dict):
        text["clinical_context"] = data["clinical_context"]
    if text:
        text["clinical_notes"] = "\n".join(str(value) for value in text.values() if not isinstance(value, dict))

    evidence["source_paths"] = {"deterministic": True}
    return evidence


def _extract_llm_message_content(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is not None:
        return str(content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def _merge_values(left: Any, right: Any) -> Any:
    if _is_empty(left):
        return deepcopy(right)
    if _is_empty(right):
        return deepcopy(left)
    if isinstance(left, dict) and isinstance(right, dict):
        merged = deepcopy(left)
        for key, value in right.items():
            merged[key] = _merge_values(merged.get(key), value)
        return merged
    if isinstance(left, list) and isinstance(right, list):
        merged_list = deepcopy(left)
        for item in right:
            if item not in merged_list:
                merged_list.append(item)
        return merged_list[-MAX_LIST_ITEMS:]
    return deepcopy(left)


def merge_evidence(items: list[dict[str, Any]]) -> dict[str, Any]:
    merged = _empty_evidence()
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in EVIDENCE_KEYS:
            merged[key] = _merge_values(merged.get(key), item.get(key))
    return dict(_compact_value(merged))


async def _extract_chunk_with_llm(chunk: dict[str, Any], seed: dict[str, Any]) -> dict[str, Any]:
    from .common.call_llm import extract_json_from_llm_response, get_llm_response

    messages = [
        {
            "role": "system",
            "content": (
                "你是医疗病例 evidence 抽取器。把输入 JSON 归一化为固定 EvidenceIndex。"
                "只抽取输入中真实存在的信息，不要编造。保留 URL、数组、报告、药名、孕周、生命体征、检验、影像、产程、新生儿等证据。"
                "字段名不需要匹配下游工具 schema。只输出 JSON。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "evidence_schema_keys": list(EVIDENCE_KEYS),
                    "seed_evidence_from_rules": compact_seed_for_extraction(seed),
                    "input_chunk": chunk,
                    "output_format": _empty_evidence(),
                },
                ensure_ascii=False,
                default=str,
            ),
        },
    ]
    response = await get_llm_response(messages, stream=False, max_tokens=8000)
    content = _extract_llm_message_content(response)
    parsed = extract_json_from_llm_response(content)
    if not isinstance(parsed, dict):
        raise ValueError("LLM evidence extractor did not return a JSON object")
    return parsed


async def extract_evidence(user_data: dict[str, Any], *, use_llm: bool = True) -> dict[str, Any]:
    deterministic = build_deterministic_evidence(user_data)
    if not use_llm:
        return deterministic

    chunks = _top_level_chunks(user_data)
    extracted: list[dict[str, Any]] = [deterministic]
    try:
        for chunk in chunks:
            extracted.append(await _extract_chunk_with_llm(chunk, deterministic))
    except Exception as exc:
        deterministic["extractor_error"] = f"LLM evidence extractor failed; used deterministic evidence: {exc}"
        return deterministic
    return merge_evidence(extracted)
