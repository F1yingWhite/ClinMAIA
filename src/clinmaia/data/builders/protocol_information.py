"""Measure visible clinical information without consulting prediction labels."""

import math

from clinmaia.clinical.general_obstetrics import parse_user
from clinmaia.data.clinical_records import has, unpack_records

DESCRIPTORS = {
    "duplicate_source_components",
    "record_type",
    "subject",
    "item_code",
    "item_name",
    "item",
    "unit",
    "vessel",
    "fetus_label",
    "reference_range",
    "abnormal_flag",
    "source_abnormal_flag",
    "evidence_id",
    "evidence_type",
    "keywords",
    "summary",
    "exact_dates_visible",
    "laboratory_availability_time",
    "policy",
    "record_week_formula",
    "gestational_age_anchor_available",
    "gestational_age_anchor_method",
    "latest_available_gestational_week_bin",
    "gestational_week_bin",
    "gestational_age_method",
    "gestational_age_reference",
    "prediction_time",
    "prediction_time_policy",
    "relative_time_reference",
    "time_precision",
    "timing_basis",
    "unit_status",
    "source_path",
    "report_id",
    "available_modalities",
    "preoperative_imaging_report",
    "available_media",
    "deidentified_image",
    "image_count",
    "prior_delivery_interval_endpoint",
    "record_count_is_not_lifetime_surgery_count",
}


TIMES = ("ga_weeks", "relative_days_before_anchor", "days_before_operation", "hours_before_operation")


ALIASES = {"age_years": "age", "gravida": "gravidity", "para": "parity"}


def information(row, payload=None):
    """Count observed clinical fields and timepoints using the frozen field rules."""
    payload = parse_user(row) if payload is None else payload
    fields, observed, points, seen = set(), set(), set(), set()

    def add(key, value):
        key = ALIASES.get(key, key)
        seen.add(key)
        if has(value) and not (isinstance(value, str) and value.strip().lower() in {"unknown", "not_documented"}):
            fields.add(key)

    def walk(value):
        if isinstance(value, dict):
            if "column_groups" in value or "record_groups" in value or ("columns" in value and "rows" in value):
                walk(unpack_records(value))
                return
            measurement_value = value.get("value") if has(value.get("value")) else value.get("raw_result")
            measurement = has(measurement_value) and any(has(value.get(k)) for k in ("item_code", "item_name", "item"))
            report = any(has(value.get(k)) for k in ("findings", "impression"))
            if measurement:
                name = str(value.get("item_code") or value.get("item_name") or value.get("item")).strip().lstrip("*")
                key = "observation:" + name
                add(key, measurement_value)
                observed.add(key)
            if report:
                observed.add("report:" + str(value.get("modality") or "imaging"))
            dated_clinical = any(key in value for key in TIMES) and any(
                key not in DESCRIPTORS and key not in TIMES and key != "value" and has(child)
                for key, child in value.items()
            )
            if dated_clinical and not measurement and not report:
                for key, child in value.items():
                    if key not in DESCRIPTORS and key not in TIMES and has(child):
                        observed.add("observation:" + key)
            if measurement or report or dated_clinical:
                for key in TIMES:
                    number = value.get(key)
                    if isinstance(number, (int, float)) and not isinstance(number, bool) and math.isfinite(number):
                        # Count clinical calendar-day resolution, not each lab or floating timestamp.
                        if key == "ga_weeks":
                            points.add(("gestational_day", math.floor(number * 7 + 0.004)))
                        else:
                            days = number / 24 if key == "hours_before_operation" else number
                            points.add(("days_before_anchor", math.floor(days + 0.00001)))
                        break
            for key, child in value.items():
                if key in DESCRIPTORS or key in TIMES or (measurement and key in {"value", "raw_result"}):
                    continue
                if isinstance(child, (dict, list)):
                    walk(child)
                else:
                    add(key, child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload.get("patient_profile", {}))
    for evidence in payload["evidence_items"]:
        walk(evidence.get("content", {}))
    if any(b.get("type") == "image" for b in row["messages"][1]["content"]):
        fields.add("actual_image")
        observed.add("actual_image")
    return {
        "fields": sorted(fields),
        "seen_fields": sorted(seen),
        "observation_fields": sorted(observed),
        "timepoints": sorted(points),
        "field_count": len(fields),
        "observation_field_count": len(observed),
        "timepoint_count": len(points),
    }
