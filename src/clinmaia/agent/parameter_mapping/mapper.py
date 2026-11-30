from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from .registry import resolve_capability


@dataclass
class MappingResult:
    arguments: dict[str, Any]
    capability_id: str | None = None
    trace: dict[str, Any] = field(default_factory=dict)


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if not _is_empty(value):
            return value
    return None


def _value_from_path(data: dict[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        values: list[str] = []
        for item in value:
            values.extend(_string_list(item))
        return values
    if isinstance(value, dict):
        dict_values: list[str] = []
        for item in value.values():
            dict_values.extend(_string_list(item))
        return dict_values
    return []


def _is_http_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _looks_like_url_or_path(value: str) -> bool:
    lowered = value.lower().strip()
    image_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".dcm", ".nii", ".nii.gz")
    return lowered.startswith(("http://", "https://", "file://")) or lowered.endswith(image_suffixes)


def _first_url_or_path(value: Any) -> str:
    for item in _string_list(value):
        if _looks_like_url_or_path(item):
            return item.strip()
    return ""


def _url_or_path_list(value: Any) -> list[str]:
    return list(dict.fromkeys(item.strip() for item in _string_list(value) if _looks_like_url_or_path(item)))


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match:
        text = match.group(0)
    try:
        return float(text)
    except ValueError:
        return None


def _number_list(value: Any) -> list[float]:
    if isinstance(value, dict):
        return _number_list(_first_non_empty(value.get("values"), value.get("valueList"), value.get("data")))
    if not isinstance(value, list):
        number = _number(value)
        return [number] if number is not None else []
    values: list[float] = []
    for item in value:
        number = _number(item)
        if number is not None:
            values.append(number)
    return values


def _list_value(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        values = _first_non_empty(value.get("values"), value.get("valueList"), value.get("data"))
        return values if isinstance(values, list) else []
    return []


def _dict_first(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    lowered = {str(key).lower(): value for key, value in mapping.items()}
    for key in keys:
        if key in mapping:
            return mapping[key]
        lowered_value = lowered.get(key.lower())
        if lowered_value is not None:
            return lowered_value
    return None


def _fill_missing(arguments: dict[str, Any], key: str, value: Any, mapped_fields: dict[str, str]) -> None:
    if _is_empty(value) or not _is_empty(arguments.get(key)):
        return
    arguments[key] = value
    mapped_fields[key] = "deterministic_evidence"


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _clinical_context_from_evidence(evidence: dict[str, Any]) -> str:
    values: list[str] = []
    for path in (
        "reports.genetic",
        "screening.genetic",
        "screening",
        "text.clinical_notes",
        "text.admissionPrimaryDiagnosis",
        "text.admissionSecondaryDiagnosis",
        "text.dischargePrimaryDiagnosis",
        "text.dischargeSecondaryDiagnosis",
        "text.chief_complaint",
        "text.present_illness_history",
        "pregnancy.gestational_age_weeks",
    ):
        value = _value_from_path(evidence, path)
        if not _is_empty(value):
            values.append(_text(value))
    return " | ".join(values)[:5000]


def _normalize_lab_record(source_key: str, item: dict[str, Any]) -> dict[str, Any] | None:
    def text_or_empty(*values: Any) -> str:
        value = _first_non_empty(*values)
        return "" if value is None else str(value)

    item_name = _first_non_empty(
        item.get("item_name"),
        item.get("itemName"),
        item.get("testItemName"),
        item.get("name"),
        item.get("projectName"),
        item.get("testName"),
    )
    result = _first_non_empty(item.get("result"), item.get("testResult"), item.get("value"))
    if _is_empty(item_name) or _is_empty(result):
        return None
    return {
        "report_name": text_or_empty(item.get("report_name"), item.get("reportName"), source_key),
        "item_name": str(item_name),
        "result": result,
        "unit": text_or_empty(item.get("unit"), item.get("testUnit")),
        "reference_range": text_or_empty(item.get("reference_range"), item.get("referenceRange")),
        "abnormal_flag": text_or_empty(item.get("abnormal_flag"), item.get("abnormalFlag"), item.get("flag")),
        "sample_time": text_or_empty(item.get("sample_time"), item.get("sampleTime")),
        "report_time": text_or_empty(item.get("report_time"), item.get("reportTime"), item.get("reportDt")),
        "category": "lab",
    }


def _iter_lab_items(record: Any) -> list[dict[str, Any]]:
    if isinstance(record, list):
        return [item for item in record if isinstance(item, dict)]
    if isinstance(record, dict):
        for key in ("items", "records", "details", "resultList", "testItems"):
            value = record.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [record]
    return []


def _lab_records_from_evidence(evidence: dict[str, Any], *, max_records: int = 80) -> list[dict[str, Any]]:
    labs = evidence.get("labs") if isinstance(evidence, dict) else {}
    if not isinstance(labs, dict):
        return []
    containers: list[Any] = []
    for key in ("selected_records", "raw", "records"):
        value = labs.get(key)
        if not _is_empty(value):
            containers.append(value)
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for container in containers:
        iterable: list[tuple[Any, Any]]
        if isinstance(container, dict):
            iterable = list(container.items())
        elif isinstance(container, list):
            iterable = list(enumerate(container))
        else:
            iterable = []
        for source_key, record in iterable:
            for item in _iter_lab_items(record):
                normalized = _normalize_lab_record(str(source_key), item)
                if normalized:
                    signature = (
                        normalized["item_name"],
                        str(normalized["result"]),
                        normalized["unit"],
                        normalized["report_time"],
                    )
                    if signature in seen:
                        continue
                    seen.add(signature)
                    records.append(normalized)
                if len(records) >= max_records:
                    return records
    return records


def _gdm_lab_from_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    lab: dict[str, Any] = {}
    ogtt: dict[str, Any] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        name = str(record.get("item_name") or record.get("report_name") or "").lower()
        result = _number(record.get("result"))
        if result is None:
            continue
        if "hba1c" in name or "糖化" in name:
            lab["HbA1c"] = result
            continue
        if "ogtt" in name or "服糖" in name or "葡萄糖" in name or "血糖" in name:
            if "1h" in name or "一小时" in name or "1小时" in name:
                ogtt["1h"] = result
            elif "2h" in name or "二小时" in name or "2小时" in name:
                ogtt["2h"] = result
            elif "3h" in name or "三小时" in name or "3小时" in name:
                ogtt["3h"] = result
            elif "空腹" in name or "fasting" in name or "0h" in name:
                ogtt["fasting"] = result
    if ogtt:
        lab["OGTT_75g"] = ogtt
    return lab


def _drug_names_from_evidence(evidence: dict[str, Any]) -> list[str]:
    drugs = evidence.get("drugs") if isinstance(evidence, dict) else []
    names: list[str] = []
    if isinstance(drugs, list):
        for item in drugs:
            if isinstance(item, str):
                names.append(item.strip())
            elif isinstance(item, dict):
                names.extend(
                    _string_list(_first_non_empty(item.get("orderName"), item.get("drug_name"), item.get("name")))
                )
    elif isinstance(drugs, str):
        names.extend(_string_list(drugs))
    return list(dict.fromkeys(name for name in names if name))


def _patient_id_from_evidence(evidence: dict[str, Any]) -> str:
    value = _first_non_empty(
        _value_from_path(evidence, "patient.patient_id"),
        _value_from_path(evidence, "patient.id"),
        _value_from_path(evidence, "patient_id"),
        _value_from_path(evidence, "case_id"),
        _value_from_path(evidence, "patient.medicalRecordNo"),
        _value_from_path(evidence, "patient.medical_record_no"),
    )
    return "" if value is None else str(value)


def _gestational_weeks_from_evidence(evidence: dict[str, Any]) -> float | None:
    return _number(
        _first_non_empty(
            _value_from_path(evidence, "pregnancy.gestational_age_weeks"),
            _value_from_path(evidence, "pregnancy.gestational_weeks"),
            _value_from_path(evidence, "pregnancy.gestational_age"),
        )
    )


def canonical_image_value(evidence: dict[str, Any], field_name: str) -> Any:
    images = evidence.get("images") if isinstance(evidence, dict) else {}
    if not isinstance(images, dict):
        images = {}

    if field_name == "ultrasound_image_url":
        return _first_url_or_path(_first_non_empty(images.get("ultrasound_dicom"), images.get("ultrasound")))
    if field_name == "cervical_image_url":
        return _first_url_or_path(_first_non_empty(images.get("cervical_ultrasound"), images.get("ultrasound")))
    if field_name == "dicom_image_url":
        return _first_url_or_path(_first_non_empty(images.get("ultrasound_dicom"), images.get("ultrasound")))
    if field_name == "mri_image_url":
        return _first_url_or_path(images.get("mri"))
    if field_name == "fundus_image_url":
        return _first_url_or_path(images.get("fundus"))
    if field_name == "meal_image_url" or field_name == "food_image_url":
        return _first_url_or_path(_first_non_empty(images.get("meal"), images.get("food")))
    if field_name == "annotation_image_url":
        return _first_url_or_path(images.get("annotation"))
    if field_name == "ultrasound_montage_image_url":
        return _first_url_or_path(_first_non_empty(images.get("ultrasound_montage"), images.get("ultrasound")))
    if field_name == "chest_xray_image_url":
        return _first_url_or_path(_first_non_empty(images.get("chest_xray"), images.get("xray")))
    if field_name == "dicom_series_urls":
        urls = _url_or_path_list(_first_non_empty(images.get("ultrasound_dicom_series"), images.get("mri")))
        return urls or None
    return None


def _birth_weight_from_evidence(evidence: dict[str, Any]) -> float | None:
    for path in ("neonate.birth_weight", "neonate.birthWeight", "patient.birth_weight", "delivery.birth_weight"):
        number = _number(_value_from_path(evidence, path))
        if number is not None:
            return number
    return None


def _time_values_from_node(node: Any) -> tuple[list[str], list[float]]:
    if isinstance(node, dict):
        times = _string_list(_first_non_empty(node.get("times"), node.get("time"), node.get("sequence_times")))
        values = _number_list(_first_non_empty(node.get("values"), node.get("value"), node.get("sequence_values")))
        if values:
            if not times:
                times = [str(index) for index in range(len(values))]
            return times[: len(values)], values
    if isinstance(node, list):
        row_times: list[str] = []
        row_values: list[float] = []
        for index, item in enumerate(node):
            if isinstance(item, dict):
                number = _number(_first_non_empty(item.get("value"), item.get("result"), item.get("amount")))
                if number is None:
                    continue
                row_values.append(number)
                row_times.append(
                    str(_first_non_empty(item.get("time"), item.get("recordTime"), item.get("sample_time"), index))
                )
            else:
                number = _number(item)
                if number is not None:
                    row_values.append(number)
                    row_times.append(str(index))
        if row_values:
            return row_times, row_values
    return [], []


def _time_series_pair(evidence: dict[str, Any], series_name: str) -> tuple[list[str], list[float]]:
    candidates = (
        _value_from_path(evidence, f"time_series.{series_name}"),
        _value_from_path(evidence, series_name),
    )
    for candidate in candidates:
        times, values = _time_values_from_node(candidate)
        if values:
            return times, values
    return [], []


def _vital_series_from_evidence(evidence: dict[str, Any]) -> dict[str, list[Any]]:
    sbp_keys = ("sbp", "systolic", "sbp_values", "收缩压", "鏀剁缉鍘?", "閺€鍓佺級閸?")
    dbp_keys = ("dbp", "diastolic", "dbp_values", "舒张压", "鑸掑紶鍘?", "閼告帒绱堕崢?")
    pulse_keys = ("pulse", "heart_rate", "pulse_values", "脉搏", "鑴夋悘", "閼村鎮?")
    respiration_keys = ("respiration", "respiratory_rate", "respiration_values", "呼吸")
    candidates = (
        _value_from_path(evidence, "time_series.vitals"),
        _value_from_path(evidence, "vitals.sequence"),
        _value_from_path(evidence, "vitals.blood_pressure"),
        _value_from_path(evidence, "vitals.visits"),
    )
    for candidate in candidates:
        if isinstance(candidate, dict):
            times = _string_list(
                _first_non_empty(candidate.get("times"), candidate.get("time"), candidate.get("vital_times"))
            )
            sbp_node = _dict_first(candidate, sbp_keys)
            dbp_node = _dict_first(candidate, dbp_keys)
            pulse_node = _dict_first(candidate, pulse_keys)
            respiration_node = _dict_first(candidate, respiration_keys)
            sbp = _number_list(sbp_node)
            dbp = _number_list(dbp_node)
            pulse = _number_list(pulse_node)
            respiration = _number_list(respiration_node)
            count = min(len(sbp), len(dbp), len(pulse) if pulse else len(sbp))
            if count:
                if not times:
                    times = _string_list(
                        _first_non_empty(
                            sbp_node.get("time") if isinstance(sbp_node, dict) else None,
                            dbp_node.get("time") if isinstance(dbp_node, dict) else None,
                            pulse_node.get("time") if isinstance(pulse_node, dict) else None,
                        )
                    )
                if len(times) < count:
                    times.extend(str(index) for index in range(len(times), count))
                result: dict[str, list[Any]] = {
                    "vital_times": times[:count],
                    "sbp_values": sbp[:count],
                    "dbp_values": dbp[:count],
                    "pulse_values": pulse[:count] if pulse else [],
                }
                if respiration:
                    result["respiration_values"] = respiration[:count]
                return result
        if isinstance(candidate, list):
            rows: list[dict[str, Any]] = []
            for index, item in enumerate(candidate):
                if not isinstance(item, dict):
                    continue
                sbp_val = _number(_first_non_empty(item.get("sbp"), item.get("systolic"), item.get("sbp_value")))
                dbp_val = _number(_first_non_empty(item.get("dbp"), item.get("diastolic"), item.get("dbp_value")))
                pulse_val = _number(_first_non_empty(item.get("pulse"), item.get("heart_rate")))
                if sbp_val is None or dbp_val is None:
                    continue
                rows.append(
                    {
                        "time": str(_first_non_empty(item.get("time"), item.get("recordTime"), index)),
                        "sbp": sbp_val,
                        "dbp": dbp_val,
                        "pulse": pulse_val,
                        "respiration": _number(_first_non_empty(item.get("respiration"), item.get("respiratory_rate"))),
                    }
                )
            if rows:
                result = {
                    "vital_times": [row["time"] for row in rows],
                    "sbp_values": [row["sbp"] for row in rows],
                    "dbp_values": [row["dbp"] for row in rows],
                    "pulse_values": [row["pulse"] for row in rows if row.get("pulse") is not None],
                    "respiration_values": [row["respiration"] for row in rows if row.get("respiration") is not None],
                }
                return result
    return {}


def _bp_sequence_from_evidence(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    vitals = _vital_series_from_evidence(evidence)
    times = vitals.get("vital_times") or []
    sbp_values = vitals.get("sbp_values") or []
    dbp_values = vitals.get("dbp_values") or []
    pulse_values = vitals.get("pulse_values") or []
    count = min(len(times), len(sbp_values), len(dbp_values))
    sequence: list[dict[str, Any]] = []
    for index in range(count):
        record = {
            "time": times[index],
            "relative_med_hours": float(index),
            "sbp": sbp_values[index],
            "dbp": dbp_values[index],
        }
        if index < len(pulse_values):
            record["pulse"] = int(round(float(pulse_values[index])))
        sequence.append(record)
    return sequence


def _ctg_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    ctg = _first_non_empty(_value_from_path(evidence, "ctg"), _value_from_path(evidence, "time_series.ctg"))
    if not isinstance(ctg, dict):
        return {}
    mapped: dict[str, Any] = {}
    fhr = _number_list(_first_non_empty(ctg.get("fhr_sequence"), ctg.get("fhr")))
    toco = _number_list(_first_non_empty(ctg.get("toco_sequence"), ctg.get("toco")))
    if fhr:
        mapped["fhr_sequence"] = fhr
    if toco:
        mapped["toco_sequence"] = toco
    image_path = _first_non_empty(ctg.get("image_path"), ctg.get("ctg_image_path"))
    if not _is_empty(image_path):
        mapped["image_path"] = str(image_path)
        mapped["ctg_image_path"] = str(image_path)
    if not _is_empty(ctg.get("start_time")):
        mapped["ctg_start_time"] = str(ctg["start_time"])
    if not _is_empty(ctg.get("features")):
        mapped["ctg_text_features"] = _text(ctg["features"])
    return mapped


def _generic_sequence_from_evidence(evidence: dict[str, Any], capability_id: str) -> Any:
    path_by_capability = {
        "hdp_risk_and_control_eval": "time_series.vitals",
        "glucose_time_series": "time_series.glucose",
        "fetal_growth_time_series": "time_series.fetal_growth",
        "umbilical_artery_time_series": "time_series.umbilical_artery",
    }
    value = _value_from_path(evidence, path_by_capability.get(capability_id, ""))
    if not _is_empty(value):
        if capability_id == "hdp_risk_and_control_eval":
            bp_sequence = _bp_sequence_from_evidence(evidence)
            return bp_sequence or value
        return value
    return _value_from_path(evidence, "time_series.sequence")


def _bilirubin_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    times, values = _time_series_pair(evidence, "bilirubin")
    if not values:
        times, values = _time_values_from_node(_value_from_path(evidence, "neonate.bilirubin"))
    if not values:
        return {}
    return {"sequence_times": times, "sequence_values": values, "bilirubin_values": values}


def _growth_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    growth = _first_non_empty(
        _value_from_path(evidence, "time_series.neonatal_growth"), _value_from_path(evidence, "neonate.growth")
    )
    if not isinstance(growth, dict):
        return {}
    mapped: dict[str, Any] = {}
    for field_name, keys in {
        "age_days": ("age_days", "ages"),
        "weight_values": ("weight_values", "weight"),
        "length_height_values": ("length_height_values", "height", "length"),
        "head_circumference_values": ("head_circumference_values", "head_circumference"),
    }.items():
        for key in keys:
            values = _number_list(growth.get(key))
            if values:
                mapped[field_name] = values
                break
    if not _is_empty(growth.get("sex")):
        mapped["sex"] = str(growth["sex"])
    else:
        sex = _first_non_empty(_value_from_path(evidence, "neonate.sex"), _value_from_path(evidence, "patient.sex"))
        if not _is_empty(sex):
            mapped["sex"] = str(sex)
    if not _is_empty(growth.get("country")):
        mapped["country"] = str(growth["country"])
    if mapped.get("age_days"):
        mapped["target_age_days"] = float(mapped["age_days"][-1]) + 30
        mapped["delta_days"] = 30
    return mapped


def _pixel_size_mm(evidence: dict[str, Any]) -> float | None:
    for path in (
        "measurements.pixel_size_mm",
        "measurements.pixelSpacing",
        "images.pixel_size_mm",
        "pixel_size_mm",
    ):
        number = _number(_value_from_path(evidence, path))
        if number is not None and number > 0:
            return number
    return None


def _genetic_value_from_evidence(evidence: dict[str, Any], field_name: str) -> Any:
    paths = {
        "candidates": (
            "genetics.candidates",
            "reports.genetic.candidates",
            "screening.genetic.candidates",
            "candidates",
        ),
        "observations": (
            "screening.observations",
            "screening.genetic.observations",
            "reports.genetic.observations",
            "observations",
        ),
        "cnv_findings": (
            "genetics.cnv_findings",
            "reports.genetic.cnv_findings",
            "screening.genetic.cnv_findings",
            "cnv_findings",
        ),
        "phenotypes": (
            "genetics.phenotypes",
            "reports.genetic.phenotypes",
            "screening.genetic.phenotypes",
            "phenotypes",
        ),
        "genome_build": (
            "genetics.genome_build",
            "reports.genetic.genome_build",
            "screening.genetic.genome_build",
            "genome_build",
        ),
        "fetal_fraction": (
            "screening.fetal_fraction",
            "screening.genetic.fetal_fraction",
            "reports.genetic.fetal_fraction",
            "fetal_fraction",
        ),
    }
    if field_name in {"case_id", "event_id"}:
        return _patient_id_from_evidence(evidence)
    if field_name == "report_text":
        return _clinical_context_from_evidence(evidence)
    for path in paths.get(field_name, ()):
        value = _value_from_path(evidence, path)
        if not _is_empty(value):
            return value
    return None


def map_deterministic_arguments(
    identifier: str,
    evidence: dict[str, Any],
    proposed: dict[str, Any] | None = None,
    *,
    allowed_fields: set[str] | None = None,
) -> MappingResult:
    spec = resolve_capability(identifier)
    arguments = dict(proposed or {})
    trace: dict[str, Any] = {"identifier": identifier}
    if spec is None:
        trace["status"] = "unknown_capability"
        return MappingResult(arguments=arguments, capability_id=None, trace=trace)

    trace["capability_id"] = spec.capability_id
    mapped_fields: dict[str, str] = {}
    fields = spec.argument_fields
    if allowed_fields is not None:
        fields = tuple(field for field in fields if field in allowed_fields)

    for field_name in fields:
        if field_name == "pixel_size_mm":
            _fill_missing(arguments, field_name, _pixel_size_mm(evidence), mapped_fields)
        elif field_name in {
            "ultrasound_image_url",
            "cervical_image_url",
            "dicom_image_url",
            "mri_image_url",
            "fundus_image_url",
            "meal_image_url",
            "food_image_url",
            "annotation_image_url",
            "ultrasound_montage_image_url",
            "chest_xray_image_url",
            "dicom_series_urls",
        }:
            _fill_missing(arguments, field_name, canonical_image_value(evidence, field_name), mapped_fields)
        elif field_name == "records":
            _fill_missing(arguments, field_name, _lab_records_from_evidence(evidence), mapped_fields)
        elif field_name == "lab":
            _fill_missing(
                arguments, field_name, _gdm_lab_from_records(_lab_records_from_evidence(evidence)), mapped_fields
            )
        elif field_name == "clinical_context":
            _fill_missing(arguments, field_name, _clinical_context_from_evidence(evidence), mapped_fields)
        elif spec.capability_id in {"genetic_wes_risk", "genetic_nipt_risk", "genetic_cnv_risk"} and field_name in {
            "case_id",
            "event_id",
            "candidates",
            "observations",
            "cnv_findings",
            "phenotypes",
            "genome_build",
            "fetal_fraction",
            "report_text",
        }:
            _fill_missing(arguments, field_name, _genetic_value_from_evidence(evidence, field_name), mapped_fields)
        elif field_name == "drug_names":
            _fill_missing(arguments, field_name, _drug_names_from_evidence(evidence), mapped_fields)
        elif field_name == "patient_id":
            _fill_missing(arguments, field_name, _patient_id_from_evidence(evidence), mapped_fields)
        elif field_name in {"gestational_weeks", "gestational_age", "gestational_age_weeks"}:
            _fill_missing(arguments, field_name, _gestational_weeks_from_evidence(evidence), mapped_fields)
        elif field_name == "birth_weight":
            _fill_missing(arguments, field_name, _birth_weight_from_evidence(evidence), mapped_fields)
        elif field_name == "sequence" and spec.capability_id in {
            "hdp_risk_and_control_eval",
            "glucose_time_series",
            "fetal_growth_time_series",
            "umbilical_artery_time_series",
        }:
            _fill_missing(
                arguments, field_name, _generic_sequence_from_evidence(evidence, spec.capability_id), mapped_fields
            )
        elif field_name == "sequence_values" and spec.capability_id == "hdp_risk_and_control_eval":
            _fill_missing(arguments, field_name, _bp_sequence_from_evidence(evidence), mapped_fields)
        elif spec.capability_id == "delivery_mode_prediction" and field_name in {"sequence_times", "sequence_values"}:
            times, values = _time_series_pair(evidence, "cervical_dilation")
            _fill_missing(arguments, "sequence_times", times, mapped_fields)
            _fill_missing(arguments, "sequence_values", values, mapped_fields)
        elif spec.capability_id == "postpartum_bleeding" and field_name in {"bleeding_times", "bleeding_values"}:
            times, values = _time_series_pair(evidence, "bleeding")
            if not values:
                times, values = _time_values_from_node(
                    _first_non_empty(
                        _value_from_path(evidence, "delivery.bleeding"),
                        _value_from_path(evidence, "postpartum.bleeding"),
                    )
                )
            _fill_missing(arguments, "bleeding_times", times, mapped_fields)
            _fill_missing(arguments, "bleeding_values", values, mapped_fields)
        elif spec.capability_id in {"postpartum_bleeding", "asphyxia_vital_signs"} and field_name in {
            "vital_times",
            "sbp_values",
            "dbp_values",
            "pulse_values",
            "respiration_values",
        }:
            vital_series = _vital_series_from_evidence(evidence)
            _fill_missing(arguments, field_name, vital_series.get(field_name), mapped_fields)
        elif spec.capability_id == "ctg_fetal_status" and field_name in {
            "fhr_sequence",
            "toco_sequence",
            "ctg_start_time",
            "ctg_text_features",
        }:
            _fill_missing(arguments, field_name, _ctg_from_evidence(evidence).get(field_name), mapped_fields)
        elif spec.capability_id == "bilirubin_time_series" and field_name in {
            "sequence_times",
            "sequence_values",
            "bilirubin_values",
        }:
            _fill_missing(arguments, field_name, _bilirubin_from_evidence(evidence).get(field_name), mapped_fields)
        elif spec.capability_id == "postnatal_growth" and field_name in {
            "age_days",
            "weight_values",
            "length_height_values",
            "head_circumference_values",
            "sex",
            "country",
            "target_age_days",
            "delta_days",
        }:
            _fill_missing(arguments, field_name, _growth_from_evidence(evidence).get(field_name), mapped_fields)

    trace["mapped_fields"] = mapped_fields
    trace["status"] = "mapped" if mapped_fields else "no_fields_mapped"
    return MappingResult(arguments=arguments, capability_id=spec.capability_id, trace=trace)
