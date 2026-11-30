from __future__ import annotations

import importlib
import json
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from .evidence_extractor import compact_evidence_for_prompt
from .parameter_mapping import map_deterministic_arguments
from .schemas import CaseBrief, EvidenceItem, ToolCallPlan

TASK_SCHEMAS: dict[str, dict[str, Any]] = {
    "estimate_food_nutrition_from_image": {
        "required": {"food_image_url": "string"},
        "optional": {"dish_id": "string"},
    },
    "classify_fetal_ultrasound_image": {"required": {"ultrasound_image_url": "string"}},
    "localize_fetal_region_ellipse": {
        "required": {"ultrasound_image_url": "string"},
        "optional": {"patient_id": "string"},
    },
    "analyze_placenta_mri_phenotype": {
        "required": {"dicom_series_urls": "array"},
        "optional": {"modality_id": "string", "accno": "string"},
    },
    "classify_fetal_ultrasound_plane": {
        "required": {"ultrasound_image_url": "string"},
        "optional": {"patient_id": "string"},
    },
    "measure_fetal_head_circumference": {
        "required": {"ultrasound_image_url": "string"},
        "optional": {
            "dicom_image_url": "string",
            "dicom_series_urls": "array",
            "pixel_size_mm": "number",
            "scale_bar_length_mm": "number",
            "annotation_image_url": "string",
        },
    },
    "classify_cervical_image_type": {
        "required": {"cervical_image_url": "string"},
        "optional": {"image_name": "string"},
    },
    "predict_fundus_multilabel_conditions": {
        "required": {"fundus_image_url": "string"},
        "optional": {"decision_threshold": "number"},
    },
    "generate_ultrasound_report": {
        "required": {"ultrasound_montage_image_url": "string"},
        "optional": {"patient_id": "string"},
    },
    "amniotic_fluid_volume": {"required": {"ultrasound_montage_image_url": "string"}},
    "umbilical_cord_abnormality": {"required": {"ultrasound_montage_image_url": "string"}},
    "postpartum_hemorrhage_risk": {"required": {"ultrasound_montage_image_url": "string"}},
    "classify_chest_xray_image": {
        "required": {"chest_xray_image_url": "string"},
        "optional": {"image_name": "string"},
    },
    "task17_1_delivery_outcome_classification": {"required_any": [["input_text", "input_data"]]},
    "delivery_outcome": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"payload": "object", "case_context": "object", "artifacts": "array"},
    },
    "task2_1_gdm_ogtt_eval": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"lab": "object", "gestational_weeks": "number", "max_new_tokens": "number"},
    },
    "task5_1_lactation_drug_safety": {"required": {"drug_names": "array"}},
    "task8_2_lactation_risk_level": {"required": {"drug_names": "array"}},
    "genetic_wes_risk": {
        "required_any": [["candidates", "report_text"]],
        "optional": {"case_id": "string", "phenotypes": "array", "genome_build": "string"},
    },
    "genetic_nipt_risk": {
        "required_any": [["observations", "report_text"]],
        "optional": {"event_id": "string", "gestational_age": "number", "fetal_fraction": "number"},
    },
    "genetic_cnv_risk": {
        "required_any": [["cnv_findings", "report_text"]],
        "optional": {"case_id": "string", "phenotypes": "array", "genome_build": "string"},
    },
    "task25_1_interpret_excel_lab_report": {"required": {"records": "array"}},
    "task3_1_immune_infection_label": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"max_new_tokens": "number"},
    },
    "task4_1_maternal_thrombosis_risk": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"max_new_tokens": "number"},
    },
    "task8_1_neonatal_feeding_labels": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"max_new_tokens": "number"},
    },
    "task8_1_lactation_labels": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"max_new_tokens": "number"},
    },
    "task8_1_preterm_gut_labels": {
        "required_any": [["input_text", "input_data"]],
        "optional": {"max_new_tokens": "number"},
    },
    "task20_1_pph_classification": {"required_any": [["input_text", "input_data"]]},
    "pph_classification": {"required_any": [["input_text", "input_data"]]},
    "time_series_task7": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "sequence_times": "array",
            "sequence_values": "array",
        },
        "optional": {
            "cervical_dilation_times": "array",
            "cervical_dilation_values": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task8": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "bleeding_times": "array",
            "bleeding_values": "array",
        },
        "optional": {
            "cervical_dilation_times": "array",
            "cervical_dilation_values": "array",
            "vital_times": "array",
            "sbp_values": "array",
            "dbp_values": "array",
            "pulse_values": "array",
            "respiration_values": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "history_end_time": "string",
            "messages": "array",
        },
    },
    "time_series_task9": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "ctg_start_time": "string",
        },
        "required_any": [["image_path", "ctg_image_path", "fhr_sequence"]],
        "optional": {
            "fhr_sequence": "array",
            "toco_sequence": "array",
            "ctg_text_features": "string",
            "static_features": "object",
            "sample_metadata": "object",
            "ctg_summary": "object",
            "ctg_windows": "array",
            "admission_time": "string",
        },
    },
    "time_series_task10": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "gestational_age": "number",
            "birth_weight": "number",
        },
        "required_any": [["image_path", "ctg_image_path", "vital_times"]],
        "optional": {
            "image_path": "string",
            "ctg_image_path": "string",
            "vital_times": "array",
            "sbp_values": "array",
            "dbp_values": "array",
            "pulse_values": "array",
            "respiration_values": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "vital_summary": "object",
            "messages": "array",
        },
    },
    "time_series_task11": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "sequence_times": "array",
            "sequence_values": "array",
            "bilirubin_values": "array",
        },
        "optional": {
            "bilirubin_times": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task12": {
        "required": {
            "sample_id": "string",
            "patient_id": "string",
            "age_days": "array",
            "weight_values": "array",
            "length_height_values": "array",
            "head_circumference_values": "array",
            "sex": "string",
            "country": "string",
            "target_age_days": "number",
            "delta_days": "number",
        },
        "optional": {
            "sequence_times": "array",
            "sequence_values": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task1": {
        "required": {"sequence": "array"},
        "optional": {
            "sequence_times": "array",
            "sequence_values": "array",
            "static_features": "object",
            "feature_summary": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task2": {
        "required": {"sequence": "array"},
        "optional": {
            "sequence_times": "array",
            "sequence_values": "array",
            "static_features": "object",
            "feature_summary": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task3": {
        "required": {"sequence": "array"},
        "optional": {
            "sequence_times": "array",
            "sequence_values": "array",
            "static_features": "object",
            "feature_summary": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task4": {
        "required": {"sequence": "array"},
        "optional": {
            "sequence_times": "array",
            "sequence_values": "array",
            "static_features": "object",
            "feature_summary": "object",
            "sample_metadata": "object",
            "messages": "array",
        },
    },
    "time_series_task5": {
        "required_any": [["image_path", "ctg_image_path", "fhr_sequence"]],
        "optional": {
            "fhr_sequence": "array",
            "toco_sequence": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "ctg_summary": "object",
            "ctg_windows": "array",
            "ctg_text_features": "string",
            "admission_time": "string",
        },
    },
    "time_series_task6": {
        "required_any": [["image_path", "ctg_image_path", "fhr_sequence"]],
        "optional": {
            "fhr_sequence": "array",
            "toco_sequence": "array",
            "static_features": "object",
            "sample_metadata": "object",
            "ctg_summary": "object",
            "ctg_windows": "array",
            "ctg_text_features": "string",
            "admission_time": "string",
        },
    },
}

FREEFORM_TEXT_TASKS = {
    "task17_1_delivery_outcome_classification",
    "task3_1_immune_infection_label",
    "task4_1_maternal_thrombosis_risk",
    "task8_1_neonatal_feeding_labels",
    "task8_1_lactation_labels",
    "task8_1_preterm_gut_labels",
    "task20_1_pph_classification",
}


TASK_APPLICABILITY: dict[str, dict[str, tuple[str, ...]]] = {
    "estimate_food_nutrition_from_image": {"any_text": ("food_image_url", "meal_image_url", "food", "meal")},
    "classify_fetal_ultrasound_image": {"any_text": ("ultrasoundFiles", "ultrasound_image_url", "ultrasound")},
    "localize_fetal_region_ellipse": {
        "any_text": (
            "ultrasoundFiles",
            "ultrasound_image_url",
            "fetal ellipse",
            "fetal region",
            "胎儿区域",
            "椭圆定位",
            "胎儿分割",
        )
    },
    "classify_fetal_ultrasound_plane": {"any_text": ("ultrasoundFiles", "ultrasound_image_url", "ultrasound")},
    "measure_fetal_head_circumference": {
        "any_text": ("ultrasoundFiles", "ultrasound_image_url", "HC", "head circumference", "ultrasound")
    },
    "analyze_placenta_mri_phenotype": {"any_text": ("mri", "MRI", "dicom_series_urls")},
    "classify_cervical_image_type": {"any_text": ("cervical", "cervical_image_url")},
    "predict_fundus_multilabel_conditions": {"any_text": ("fundus", "fundus_image_url")},
    "generate_ultrasound_report": {"any_text": ("ultrasound", "ultrasound_montage_image_url")},
    "amniotic_fluid_volume": {"any_text": ("ultrasound", "ultrasound_montage_image_url", "amniotic", "羊水")},
    "umbilical_cord_abnormality": {"any_text": ("ultrasound", "ultrasound_montage_image_url", "umbilical", "脐带")},
    "postpartum_hemorrhage_risk": {"any_text": ("ultrasound", "ultrasound_montage_image_url", "hemorrhage", "出血")},
    "classify_chest_xray_image": {
        "any_text": ("chest_xray_image_url", "chest xray", "chest_xray", "pneumonia", "respiration")
    },
    "task2_1_gdm_ogtt_eval": {"any_text": ("OGTT", "glucose", "HbA1c", "血糖", "葡萄糖", "糖化")},
    "time_series_task2": {"any_text": ("insulin", "glucose", "OGTT", "HbA1c")},
    "task5_1_lactation_drug_safety": {"any_text": ("drug", "medication", "orderName")},
    "task8_2_lactation_risk_level": {"any_text": ("drug", "medication", "orderName")},
    "genetic_wes_risk": {"any_text": ("WES", "VCF", "ClinVar", "HPO", "variant", "candidate")},
    "genetic_nipt_risk": {"any_text": ("NIPT", "NIPT-PLUS", "fetal_fraction", "T21", "T18", "T13")},
    "genetic_cnv_risk": {"any_text": ("CMA", "CNV", "Array", "copy number", "deletion", "duplication")},
    "task25_1_interpret_excel_lab_report": {"any_text": ("testItemName", "testResult", "lab", "exam")},
    "task3_1_immune_infection_label": {
        "any_text": ("infection", "immune", "TORCH", "CRP", "antibody", "感染", "炎症", "免疫", "抗体", "降钙素原")
    },
    "task4_1_maternal_thrombosis_risk": {
        "any_text": ("thrombosis", "D-Dimer", "coagulation", "D-二聚体", "凝血", "血栓")
    },
    "task8_1_neonatal_feeding_labels": {"any_text": ("newborn", "feeding", "breastfeeding", "Apgar")},
    "task8_1_lactation_labels": {"any_text": ("lactation", "breastfeeding", "milk", "postpartum", "feeding")},
    "task8_1_preterm_gut_labels": {"any_text": ("preterm", "premature", "gut", "microbiota", "feeding", "newborn")},
    "delivery_outcome": {"any_text": ("delivery", "deliveryMethod", "labor", "cesarean", "vaginal")},
    "task20_1_pph_classification": {"any_text": ("postpartum hemorrhage", "bleeding", "PPH", "shock", "bloodLoss")},
    "pph_classification": {"any_text": ("postpartum hemorrhage", "bleeding", "PPH", "shock", "bloodLoss")},
    "time_series_task7": {"any_text": ("cervical", "labor", "deliveryMethod")},
    "time_series_task8": {"any_text": ("bleeding", "postpartum hemorrhage", "PPH", "bloodLoss")},
    "time_series_task9": {"any_text": ("CTG", "fhr_sequence", "toco_sequence", "Apgar")},
    "time_series_task10": {"any_text": ("Apgar", "asphyxia", "birth_weight", "babyWeight", "vital")},
    "time_series_task11": {"any_text": ("bilirubin", "jaundice", "TBIL")},
    "time_series_task12": {"any_text": ("age_days", "head_circumference", "growth")},
    "time_series_task1": {"any_text": ("blood pressure", "SBP", "DBP", "sbp", "dbp", "antihypertensive")},
    "time_series_task3": {"any_text": ("BPD", "HC", "AC", "FL", "fetal growth", "FGR")},
    "time_series_task4": {"any_text": ("umbilical artery", "S/D", "PI", "RI")},
    "time_series_task5": {"any_text": ("CTG", "fhr_sequence", "toco_sequence")},
    "time_series_task6": {"any_text": ("CTG", "fhr_sequence", "toco_sequence", "acidosis", "pH")},
}
FIELD_SOURCE_MAP: dict[str, dict[str, tuple[str, ...]]] = {
    "task2_1_gdm_ogtt_eval": {
        "lab": ("structured_evidence.labs", "labs evidence containing OGTT/HbA1c/glucose"),
        "gestational_weeks": ("case_brief.patient_profile.gestationalWeeks", "delivery.gestationalWeeks"),
    },
    "task5_1_lactation_drug_safety": {
        "drug_names": ("structured_evidence.drugs", "raw medication orders", "orderName/value"),
    },
    "task8_2_lactation_risk_level": {
        "drug_names": ("structured_evidence.drugs", "raw medication orders", "orderName/value"),
    },
    "genetic_wes_risk": {
        "candidates": ("structured_evidence.genetics.candidates", "WES or VCF candidate variants"),
        "report_text": ("structured_evidence.reports.genetic", "genetic report text"),
    },
    "genetic_nipt_risk": {
        "observations": ("structured_evidence.screening.observations", "raw NIPT observations"),
        "report_text": ("structured_evidence.reports.genetic", "NIPT report text"),
    },
    "genetic_cnv_risk": {
        "cnv_findings": ("structured_evidence.genetics.cnv_findings", "CMA or CNV findings"),
        "report_text": ("structured_evidence.reports.genetic", "CMA or CNV report text"),
    },
    "task25_1_interpret_excel_lab_report": {
        "records": ("labs evidence", "structured_evidence.labs"),
    },
    "time_series_task12": {
        "age_days": ("neonate growth follow-up records",),
        "weight_values": ("neonate growth follow-up records", "birth weight only is insufficient for forecasting"),
        "length_height_values": ("neonate growth follow-up records",),
        "head_circumference_values": ("neonate growth follow-up records",),
    },
}


def refine_tool_plan(
    plan: ToolCallPlan,
    *,
    case_brief: CaseBrief,
    clinical_questions: list[str],
    evidence_items: list[EvidenceItem],
) -> ToolCallPlan:
    from .prediction_tools import refine_prediction, task_id

    if task_id(plan.task_name):
        return ToolCallPlan.model_validate(refine_prediction(plan, evidence_items))
    proposed = plan.arguments if isinstance(plan.arguments, dict) else {}
    structured = _structured_from_items(evidence_items)
    context = _context(case_brief, clinical_questions, evidence_items, structured)
    if not _task_is_applicable(plan.task_name, context):
        return plan.model_copy(
            update={
                "arguments": {},
                "input_status": "not_relevant",
                "missing_information": [],
                "reason": f"{plan.reason}; no matching evidence source for this tool in the loaded case slice",
            }
        )
    mapped = _map_arguments(
        plan.task_name,
        proposed,
        case_brief=case_brief,
        clinical_questions=clinical_questions,
        evidence_items=evidence_items,
    )
    cleaned, missing = validate_arguments(plan.task_name, mapped)
    if missing:
        missing = _describe_missing_sources(plan.task_name, missing)
        return plan.model_copy(
            update={
                "arguments": cleaned,
                "input_status": "missing_input",
                "missing_information": missing,
                "reason": f"{plan.reason}; strict argument mapping missing required fields",
            }
        )
    return plan.model_copy(update={"arguments": cleaned, "input_status": "ready", "missing_information": []})


def _task_is_applicable(task_name: str, context: dict[str, Any]) -> bool:
    spec = TASK_APPLICABILITY.get(task_name)
    if not spec:
        return True
    text = _json_text(
        {
            "case_brief": context.get("case_brief"),
            "structured_evidence": context.get("structured_evidence"),
            "evidence_items": [
                {
                    "evidence_type": item.get("evidence_type"),
                    "source_path": item.get("source_path"),
                    "summary": item.get("summary"),
                    "keywords": item.get("keywords"),
                }
                for item in context.get("evidence_items") or []
                if isinstance(item, dict)
            ],
        },
        max_chars=50000,
    ).lower()
    return any(str(term).lower() in text for term in spec.get("any_text", ()))


def task_is_applicable(
    task_name: str,
    *,
    case_brief: CaseBrief,
    clinical_questions: list[str],
    evidence_items: list[EvidenceItem],
) -> bool:
    structured = _structured_from_items(evidence_items)
    context = _context(case_brief, clinical_questions, evidence_items, structured)
    return _task_is_applicable(task_name, context)


def _describe_missing_sources(task_name: str, missing: list[str]) -> list[str]:
    field_sources = FIELD_SOURCE_MAP.get(task_name, {})
    described: list[str] = []
    for item in missing:
        field = str(item).split(" ", 1)[0]
        sources = field_sources.get(field)
        if sources:
            described.append(f"{item} (checked: {', '.join(sources)})")
        else:
            described.append(item)
    return described


def validate_arguments(task_name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    schema = TASK_SCHEMAS.get(task_name, {})
    cleaned = _filter_allowed_arguments(task_name, _clean(arguments))
    missing: list[str] = []
    for field, expected_type in (schema.get("required") or {}).items():
        if field not in cleaned or _is_empty(cleaned.get(field)):
            missing.append(field)
            continue
        value = _coerce(cleaned[field], expected_type)
        cleaned[field] = value
        if not _matches_type(value, expected_type):
            missing.append(f"{field} expected {expected_type}")

    for group in schema.get("required_any") or []:
        if not any(not _is_empty(cleaned.get(field)) for field in group):
            missing.append(" OR ".join(group))
    if task_name == "measure_fetal_head_circumference" and _is_empty(cleaned.get("pixel_size_mm")):
        missing.append("pixel_size_mm")
    format_errors = _validate_time_series_format(task_name, cleaned)
    if format_errors:
        missing.extend(format_errors)
    cleaned = _finalize_arguments_for_task(task_name, cleaned)
    return cleaned, missing


def _finalize_arguments_for_task(task_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if task_name != "measure_fetal_head_circumference":
        return arguments
    allowed = {"ultrasound_image_url", "pixel_size_mm", "annotation_image_url"}
    return {key: value for key, value in arguments.items() if key in allowed}


def _validate_time_series_format(task_name: str, arguments: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    sequence_widths = {
        "time_series_task1": 4,
        "time_series_task2": 10,
        "time_series_task3": 7,
        "time_series_task4": 8,
    }
    if task_name in sequence_widths:
        sequence = _normalize_numeric_matrix(arguments.get("sequence"))
        if not sequence:
            return ["sequence expected non-empty 2D numeric array"]
        expected_width = sequence_widths[task_name]
        if any(len(row) != expected_width for row in sequence):
            return [f"sequence expected rows of {expected_width} numeric values"]
        arguments["sequence"] = sequence
        return []

    if task_name in {"time_series_task5", "time_series_task6"}:
        if _has_ctg_image(arguments):
            return errors
        errors.extend(_validate_parallel_number_lists(arguments, ["fhr_sequence", "toco_sequence"]))
        return errors

    if task_name == "time_series_task7":
        errors.extend(_validate_time_value_series(arguments, "sequence_times", "sequence_values"))
        return errors

    if task_name == "time_series_task8":
        errors.extend(_validate_time_value_series(arguments, "bleeding_times", "bleeding_values", nullable_values=True))
        errors.extend(
            _validate_optional_time_value_series(
                arguments, "cervical_dilation_times", "cervical_dilation_values", nullable_values=True
            )
        )
        errors.extend(
            _validate_optional_parallel_series(
                arguments,
                "vital_times",
                ["sbp_values", "dbp_values", "pulse_values", "respiration_values"],
                nullable_values=True,
            )
        )
        return errors

    if task_name == "time_series_task9":
        if not _is_iso_time(arguments.get("ctg_start_time")):
            errors.append("ctg_start_time expected ISO datetime string")
        if _has_ctg_image(arguments):
            return errors
        errors.extend(_validate_parallel_number_lists(arguments, ["fhr_sequence", "toco_sequence"]))
        return errors

    if task_name == "time_series_task10":
        if _has_ctg_image(arguments):
            return []
        errors.extend(_validate_time_value_series(arguments, "vital_times", "sbp_values", nullable_values=True))
        errors.extend(_validate_optional_list_length(arguments, "vital_times", "dbp_values"))
        errors.extend(_validate_optional_list_length(arguments, "vital_times", "pulse_values"))
        if _all_empty_numbers(arguments.get("pulse_values")):
            errors.append("pulse_values require at least one numeric value")
        if _all_empty_numbers(arguments.get("sbp_values"), arguments.get("dbp_values"), arguments.get("pulse_values")):
            errors.append("sbp_values/dbp_values/pulse_values require at least one numeric value")
        return errors

    if task_name == "time_series_task11":
        errors.extend(_validate_time_value_series(arguments, "sequence_times", "sequence_values"))
        errors.extend(_validate_optional_list_length(arguments, "sequence_times", "bilirubin_values"))
        if arguments.get("sequence_values") != arguments.get("bilirubin_values"):
            errors.append("sequence_values and bilirubin_values must describe the same history")
        return errors

    if task_name == "time_series_task12":
        age_days = _number_list(arguments.get("age_days"))
        if not age_days:
            errors.append("age_days expected non-empty numeric array")
        for field in ("weight_values", "length_height_values", "head_circumference_values"):
            errors.extend(_validate_optional_list_length(arguments, "age_days", field))
        if _all_empty_numbers(
            arguments.get("weight_values"),
            arguments.get("length_height_values"),
            arguments.get("head_circumference_values"),
        ):
            errors.append("growth values require at least one numeric value")
        return errors

    return errors


def _has_ctg_image(arguments: dict[str, Any]) -> bool:
    return not _is_empty(arguments.get("image_path")) or not _is_empty(arguments.get("ctg_image_path"))


def _normalize_numeric_matrix(value: Any) -> list[list[float]]:
    if not isinstance(value, list) or not value:
        return []
    matrix: list[list[float]] = []
    for row in value:
        if not isinstance(row, (list, tuple)) or not row:
            return []
        parsed: list[float] = []
        for item in row:
            number = _number(item)
            if number is None:
                return []
            parsed.append(number)
        matrix.append(parsed)
    return matrix


def _validate_parallel_number_lists(arguments: dict[str, Any], fields: list[str]) -> list[str]:
    errors: list[str] = []
    parsed = {field: _number_list(arguments.get(field)) for field in fields}
    for field, values in parsed.items():
        if not values:
            errors.append(f"{field} expected non-empty numeric array")
        else:
            arguments[field] = values
    lengths = {field: len(values) for field, values in parsed.items() if values}
    if lengths and len(set(lengths.values())) != 1:
        errors.append(f"{', '.join(fields)} lengths must match")
    return errors


def _validate_time_value_series(
    arguments: dict[str, Any],
    time_field: str,
    value_field: str,
    *,
    nullable_values: bool = False,
) -> list[str]:
    errors: list[str] = []
    times = _string_list(arguments.get(time_field))
    values = (
        _nullable_number_list(arguments.get(value_field))
        if nullable_values
        else _number_list(arguments.get(value_field))
    )
    if not times:
        errors.append(f"{time_field} expected non-empty ISO datetime array")
    elif not all(_is_iso_time(item) for item in times):
        errors.append(f"{time_field} expected ISO datetime strings")
    if not values:
        errors.append(f"{value_field} expected non-empty numeric array")
    if times and values and len(times) != len(values):
        errors.append(f"{time_field} and {value_field} lengths must match")
    if times:
        arguments[time_field] = times
    if values:
        arguments[value_field] = values
    return errors


def _validate_optional_time_value_series(
    arguments: dict[str, Any],
    time_field: str,
    value_field: str,
    *,
    nullable_values: bool = False,
) -> list[str]:
    if _is_empty(arguments.get(time_field)) and _is_empty(arguments.get(value_field)):
        return []
    return _validate_time_value_series(arguments, time_field, value_field, nullable_values=nullable_values)


def _validate_optional_parallel_series(
    arguments: dict[str, Any],
    time_field: str,
    value_fields: list[str],
    *,
    nullable_values: bool = False,
) -> list[str]:
    if _is_empty(arguments.get(time_field)) and all(_is_empty(arguments.get(field)) for field in value_fields):
        return []
    errors: list[str] = []
    times = _string_list(arguments.get(time_field))
    if not times:
        errors.append(f"{time_field} expected non-empty ISO datetime array")
    elif not all(_is_iso_time(item) for item in times):
        errors.append(f"{time_field} expected ISO datetime strings")
    if times:
        arguments[time_field] = times
    for field in value_fields:
        if _is_empty(arguments.get(field)):
            continue
        values = _nullable_number_list(arguments.get(field)) if nullable_values else _number_list(arguments.get(field))
        if len(values) != len(times):
            arguments.pop(field, None)
            continue
        if values:
            arguments[field] = values
    return errors


def _validate_optional_list_length(arguments: dict[str, Any], base_field: str, value_field: str) -> list[str]:
    if _is_empty(arguments.get(value_field)):
        return [f"{value_field} expected non-empty array"]
    base = arguments.get(base_field)
    values = _nullable_number_list(arguments.get(value_field))
    if not isinstance(base, list):
        return []
    if len(values) != len(base):
        return [f"{base_field} and {value_field} lengths must match"]
    arguments[value_field] = values
    return []


def _nullable_number_list(value: Any) -> list[float | None]:
    if not isinstance(value, list):
        number = _number(value)
        return [number] if number is not None else []
    parsed: list[float | None] = []
    for item in value:
        if item in (None, ""):
            parsed.append(None)
        else:
            number = _number(item)
            if number is None:
                return []
            parsed.append(number)
    return parsed


def _all_empty_numbers(*values: Any) -> bool:
    combined: list[float | None] = []
    for value in values:
        combined.extend(_nullable_number_list(value))
    return not combined or all(item is None for item in combined)


def _is_iso_time(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


def _filter_allowed_arguments(task_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    schema = TASK_SCHEMAS.get(task_name, {})
    allowed = set((schema.get("required") or {}).keys())
    allowed.update((schema.get("optional") or {}).keys())
    for group in schema.get("required_any") or []:
        allowed.update(group)
    if not allowed:
        return arguments
    return {key: value for key, value in arguments.items() if key in allowed}


def _allowed_argument_fields(task_name: str) -> set[str]:
    schema = TASK_SCHEMAS.get(task_name, {})
    allowed = set((schema.get("required") or {}).keys())
    allowed.update((schema.get("optional") or {}).keys())
    for group in schema.get("required_any") or []:
        allowed.update(group)
    return allowed


def _map_arguments(
    task_name: str,
    proposed: dict[str, Any],
    *,
    case_brief: CaseBrief,
    clinical_questions: list[str],
    evidence_items: list[EvidenceItem],
) -> dict[str, Any]:
    structured = _structured_from_items(evidence_items)
    context = _context(case_brief, clinical_questions, evidence_items, structured)
    arguments = dict(proposed)
    arguments = map_deterministic_arguments(
        task_name,
        structured,
        arguments,
        allowed_fields=_allowed_argument_fields(task_name),
    ).arguments

    if task_name in FREEFORM_TEXT_TASKS:
        return _with_default_input_data(task_name, arguments, context)

    if task_name == "task2_1_gdm_ogtt_eval":
        return _with_gdm_input_data(arguments, context)

    if task_name in {"task5_1_lactation_drug_safety", "task8_2_lactation_risk_level"}:
        existing_names = [_to_text(name).strip() for name in _string_list(arguments.get("drug_names"))]
        filtered_names = [name for name in existing_names if _is_probable_drug_name(name)]
        if filtered_names:
            arguments["drug_names"] = list(dict.fromkeys(filtered_names))[:20]
        return arguments

    if task_name in {"genetic_wes_risk", "genetic_nipt_risk", "genetic_cnv_risk"}:
        return arguments

    if task_name == "delivery_outcome":
        return _with_delivery_outcome_payload(arguments, context)

    if task_name == "task25_1_interpret_excel_lab_report":
        arguments.setdefault("patient_id", _patient_id(case_brief))
        return arguments

    if task_name in {
        "estimate_food_nutrition_from_image",
        "classify_fetal_ultrasound_image",
        "localize_fetal_region_ellipse",
        "classify_fetal_ultrasound_plane",
        "measure_fetal_head_circumference",
        "classify_cervical_image_type",
        "predict_fundus_multilabel_conditions",
        "generate_ultrasound_report",
        "amniotic_fluid_volume",
        "umbilical_cord_abnormality",
        "postpartum_hemorrhage_risk",
        "classify_chest_xray_image",
    }:
        return _map_image_arguments(task_name, arguments, context)

    if task_name == "analyze_placenta_mri_phenotype":
        return arguments

    if task_name in {"time_series_task5", "time_series_task6", "time_series_task9"}:
        return _map_ctg_arguments(task_name, arguments, case_brief, context)

    if task_name == "time_series_task10":
        arguments = _map_vitals_arguments(arguments, case_brief, context)
        return arguments

    if task_name == "time_series_task7":
        return _map_delivery_mode_arguments(arguments, case_brief, context)

    if task_name == "time_series_task8":
        return _map_bleeding_arguments(arguments, case_brief, context)

    if task_name == "time_series_task11":
        return _map_bilirubin_arguments(arguments, case_brief, context)

    if task_name == "time_series_task12":
        return _map_growth_arguments(arguments, case_brief, context)

    if task_name in {"time_series_task1", "time_series_task2", "time_series_task3", "time_series_task4"}:
        return _map_generic_sequence_arguments(task_name, arguments, context)

    return arguments


def _context(
    case_brief: CaseBrief,
    clinical_questions: list[str],
    evidence_items: list[EvidenceItem],
    structured: dict[str, Any],
) -> dict[str, Any]:
    return {
        "case_brief": case_brief.model_dump(),
        "clinical_questions": clinical_questions,
        "structured_evidence": structured,
        "evidence_items": [item.model_dump() for item in evidence_items],
    }


def _structured_from_items(evidence_items: list[EvidenceItem]) -> dict[str, Any]:
    structured: dict[str, Any] = {}
    ordered_items = sorted(
        evidence_items,
        key=lambda item: item.source_path.startswith("structured."),
    )
    for item in ordered_items:
        path = ""
        for prefix in ("structured.", "case.", "raw."):
            if item.source_path.startswith(prefix):
                path = item.source_path[len(prefix) :]
                break
        if not path:
            continue
        _set_path(structured, path, item.content)
    return structured


def _set_path(target: dict[str, Any], path: str, value: Any) -> None:
    current = target
    parts = [part for part in path.split(".") if part]
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    if parts:
        current[parts[-1]] = value


def _with_default_input_data(task_name: str, arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if _is_empty(arguments.get("input_text")) and _is_empty(arguments.get("input_data")):
        arguments["input_data"] = _freeform_input_data_for_task(task_name, context)
    elif isinstance(arguments.get("input_data"), dict):
        input_chars = len(_json_text(arguments["input_data"], max_chars=6001))
        if input_chars > 6000 or any(
            key in arguments["input_data"]
            for key in ("case_brief", "evidence_items", "raw", "raw_maternal", "raw_neonatal")
        ):
            arguments["input_data"] = _freeform_input_data_for_task(task_name, context)
    if isinstance(arguments.get("input_text"), str) and len(arguments["input_text"]) > 1200:
        arguments["input_text"] = arguments["input_text"][:1200] + "...[truncated]"
    if task_name == "task3_1_immune_infection_label":
        arguments.setdefault("max_new_tokens", 32)
    elif task_name == "task4_1_maternal_thrombosis_risk":
        arguments.setdefault("max_new_tokens", 64)
    elif task_name in {
        "task8_1_neonatal_feeding_labels",
        "task8_1_lactation_labels",
        "task8_1_preterm_gut_labels",
    }:
        arguments.setdefault("max_new_tokens", 128)
    return arguments


def _with_gdm_input_data(arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if not _is_empty(arguments.get("input_text")) or not _is_empty(arguments.get("input_data")):
        return arguments

    lab = arguments.get("lab")
    if _is_empty(lab):
        lab = _extract_gdm_lab(context)
    if _is_empty(lab):
        relevant_texts: list[str] = []
        for node in _iter_nodes(
            {
                "clinical_questions": context.get("clinical_questions") or [],
                "structured_text": _value_from_path(context, "structured_evidence.text") or {},
                "evidence_items": context.get("evidence_items") or [],
            }
        ):
            if not isinstance(node, str):
                continue
            lowered = node.lower()
            if any(term in lowered for term in ("ogtt", "glucose", "hba1c", "血糖", "葡萄糖", "糖化", "妊娠期糖尿病")):
                relevant_texts.append(node.strip())
        input_text = "\n".join(dict.fromkeys(text for text in relevant_texts if text))[:6000]
        if input_text:
            arguments["input_text"] = input_text
        return arguments

    case_brief = context.get("case_brief") or {}
    structured = context.get("structured_evidence") or {}
    input_data = {
        "lab": lab,
        "gestational_weeks": arguments.get("gestational_weeks")
        or _value_from_path(case_brief, "patient_profile.gestationalWeeks")
        or _value_from_path(case_brief, "patient_profile.gestational_age")
        or _value_from_path(case_brief, "patient_profile.gestational_age_weeks")
        or _value_from_path(structured, "delivery.gestationalWeeks"),
        "clinical_questions": context.get("clinical_questions") or [],
        "key_signals": case_brief.get("key_signals") or [],
    }
    arguments["input_data"] = _cap_tool_payload(input_data, max_chars=6000)
    return arguments


def _freeform_input_data_for_task(task_name: str, context: dict[str, Any]) -> dict[str, Any]:
    structured = context.get("structured_evidence") or {}
    case_brief = context.get("case_brief") or {}
    common = {
        "patient": _trim_for_tool_payload(case_brief.get("patient_profile") or {}, max_list_items=4),
        "pregnancy": _trim_for_tool_payload(_value_from_path(structured, "pregnancy") or {}, max_list_items=4),
        "clinical_questions": context.get("clinical_questions") or [],
        "key_signals": case_brief.get("key_signals") or [],
    }

    if task_name == "task3_1_immune_infection_label":
        payload = {
            **common,
            "labs": _select_lab_records_by_terms(
                _value_from_path(structured, "labs") or {},
                (
                    "infection",
                    "autoimmune",
                    "inflammation",
                    "TORCH",
                    "CRP",
                    "抗体",
                    "炎症",
                    "感染",
                    "免疫",
                    "C-反应蛋白",
                    "降钙素原",
                    "白细胞",
                ),
            )[:40],
            "text": _compact_text_fields(
                _value_from_path(structured, "text") or {},
                (
                    "clinical_notes",
                    "medical_history_text",
                    "clinical_high_risk_factors_text",
                    "admissionPrimaryDiagnosis",
                    "admissionSecondaryDiagnosis",
                ),
            ),
        }
    elif task_name == "task4_1_maternal_thrombosis_risk":
        payload = {
            **common,
            "labs": _select_lab_records_by_terms(
                _value_from_path(structured, "labs") or {},
                (
                    "coagulation",
                    "D-Dimer",
                    "platelet",
                    "PT",
                    "APTT",
                    "FIB",
                    "D-二聚体",
                    "凝血",
                    "血小板",
                    "纤维蛋白原",
                    "凝血酶原",
                    "活化部分凝血活酶",
                ),
            )[:40],
            "delivery": _trim_for_tool_payload(_value_from_path(structured, "delivery") or {}, max_list_items=4),
            "text": _compact_text_fields(
                _value_from_path(structured, "text") or {},
                ("clinical_notes", "medical_history_text", "admissionPrimaryDiagnosis", "admissionSecondaryDiagnosis"),
            ),
        }
    elif task_name in {
        "task8_1_neonatal_feeding_labels",
        "task8_1_lactation_labels",
        "task8_1_preterm_gut_labels",
    }:
        payload = {
            **common,
            "neonate": _trim_for_tool_payload(_value_from_path(structured, "neonate") or {}, max_list_items=4),
            "postpartum": _trim_for_tool_payload(_value_from_path(structured, "postpartum") or {}, max_list_items=4),
            "delivery": _trim_for_tool_payload(_value_from_path(structured, "delivery") or {}, max_list_items=4),
            "drugs": _extract_drug_names(context),
            "text": _compact_text_fields(
                _value_from_path(structured, "text") or {},
                ("newbornPrimaryDiagnosis", "newbornSecondaryDiagnosis", "clinical_notes", "discharge_summary"),
            ),
        }
    else:
        payload = _trim_for_tool_payload(_compact_for_prompt(structured), max_list_items=4)

    return _cap_tool_payload(payload, max_chars=6000)


def _compact_text_fields(value: Any, fields: tuple[str, ...], *, max_chars: int = 300) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    picked: dict[str, Any] = {}
    lowered = {str(key).lower(): item for key, item in value.items()}
    for field in fields:
        item = value.get(field, lowered.get(field.lower()))
        if item in (None, "", [], {}):
            continue
        if isinstance(item, str) and len(item) > max_chars:
            picked[field] = item[:max_chars] + "...[truncated]"
        else:
            picked[field] = item
    return picked


def _trim_for_tool_payload(
    value: Any,
    *,
    max_string_chars: int = 300,
    max_list_items: int = 6,
    max_dict_keys: int = 14,
) -> Any:
    if isinstance(value, dict):
        compacted: dict[str, Any] = {}
        items = [
            (key, item)
            for key, item in value.items()
            if str(key)
            not in {
                "raw",
                "raw_maternal",
                "raw_neonatal",
                "evidence_items",
                "_omitted_key_names",
                "_omitted_keys_count",
            }
        ]
        for key, item in items[:max_dict_keys]:
            compacted[str(key)] = _trim_for_tool_payload(
                item,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
                max_dict_keys=max_dict_keys,
            )
        if len(items) > max_dict_keys:
            compacted["_omitted_keys_count"] = len(items) - max_dict_keys
        return {key: item for key, item in compacted.items() if item not in (None, "", [], {})}
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value) and len(value) <= 16:
            return value
        return [
            _trim_for_tool_payload(
                item,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
                max_dict_keys=max_dict_keys,
            )
            for item in (value[-max_list_items:] if len(value) > max_list_items else value)
        ]
    if isinstance(value, str) and len(value) > max_string_chars:
        return value[:max_string_chars] + "...[truncated]"
    return value


def _cap_tool_payload(value: dict[str, Any], *, max_chars: int) -> dict[str, Any]:
    compacted = _trim_for_tool_payload(value)
    if len(_json_text(compacted, max_chars=max_chars + 1)) <= max_chars:
        return dict(compacted)
    compacted = _trim_for_tool_payload(compacted, max_string_chars=160, max_list_items=3, max_dict_keys=10)
    if len(_json_text(compacted, max_chars=max_chars + 1)) <= max_chars:
        return dict(compacted)
    return dict(_trim_for_tool_payload(compacted, max_string_chars=100, max_list_items=2, max_dict_keys=8))


def _with_delivery_outcome_payload(arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if not _is_empty(arguments.get("payload")):
        return arguments

    structured = context.get("structured_evidence") or {}
    case_brief = context.get("case_brief") or {}

    payload = {
        "patient": _trim_for_tool_payload(case_brief.get("patient_profile") or {}, max_list_items=4),
        "pregnancy": _trim_for_tool_payload(_value_from_path(structured, "pregnancy") or {}, max_list_items=4),
        "delivery": _trim_for_tool_payload(_value_from_path(structured, "delivery") or {}, max_list_items=6),
        "vitals": _trim_for_tool_payload(_value_from_path(structured, "vitals") or {}, max_list_items=6),
        "ctg": _trim_for_tool_payload(_value_from_path(structured, "ctg") or {}, max_list_items=6),
        "text": _compact_text_fields(
            _value_from_path(structured, "text") or {},
            (
                "clinical_notes",
                "medical_history_text",
                "admissionPrimaryDiagnosis",
                "admissionSecondaryDiagnosis",
                "delivery_notes",
                "chief_complaint",
                "user_request",
            ),
        ),
        "clinical_questions": context.get("clinical_questions") or [],
        "key_signals": case_brief.get("key_signals") or [],
    }

    # 如果 structured_evidence 里没有足够字段，就把整个上下文压缩给 8020，避免 payload 为空。
    if _is_empty(payload.get("delivery")) and _is_empty(payload.get("text")):
        payload["case_data"] = _trim_for_tool_payload(structured, max_list_items=4, max_dict_keys=16)

    capped_payload = _cap_tool_payload(payload, max_chars=6000)
    arguments["payload"] = capped_payload
    arguments.setdefault("input_data", capped_payload)
    arguments.setdefault(
        "input_text",
        _json_text(
            {
                "task": "delivery_outcome",
                "clinical_questions": context.get("clinical_questions") or [],
                "payload": capped_payload,
            },
            max_chars=6000,
        ),
    )
    arguments.setdefault(
        "case_context",
        {
            "case_id": case_brief.get("case_id"),
            "chief_concern": case_brief.get("chief_concern"),
            "clinical_questions": context.get("clinical_questions") or [],
        },
    )
    arguments.setdefault("artifacts", [])
    return arguments


def _map_image_arguments(task_name: str, arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    structured = context.get("structured_evidence") or {}

    def first_from_paths(paths: tuple[str, ...], prefer: tuple[str, ...]) -> str:
        for path in paths:
            value = _value_from_path(structured, path)
            if isinstance(value, str) and value.strip():
                return value.strip()
            url = _first_url(value, prefer=prefer, strict=False)
            if url:
                return url
        return _first_url(structured, prefer=prefer, strict=True) or _first_url(context, prefer=prefer, strict=True)

    image_specs: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
        "estimate_food_nutrition_from_image": (
            "food_image_url",
            (
                "nutrition.food_image_url",
                "nutrition.meal_image_url",
                "nutrition.image_url",
                "images.food",
                "images.meal",
                "food_image_url",
                "meal_image_url",
                "image_url",
                "images",
            ),
            ("food", "meal", "nutrition", "image", "url"),
        ),
        "predict_fundus_multilabel_conditions": (
            "fundus_image_url",
            (
                "ophthalmology.fundus_image_url",
                "ophthalmology.image_url",
                "fundus.fundus_image_url",
                "fundus.image_url",
                "fundus_image_url",
                "image_url",
                "images",
            ),
            ("fundus", "ophthalmology", "retina", "image", "url"),
        ),
        "classify_chest_xray_image": (
            "chest_xray_image_url",
            (
                "neonate.chest_xray_image_url",
                "neonate.image_url",
                "chest_xray.chest_xray_image_url",
                "chest_xray.image_url",
                "imaging.chest_xray_image_url",
                "images.chest_xray",
                "chest_xray_image_url",
                "image_url",
                "images",
            ),
            ("chest", "xray", "x_ray", "pneumonia", "image", "url"),
        ),
        "generate_ultrasound_report": (
            "ultrasound_montage_image_url",
            (
                "ultrasound.ultrasound_montage_image_url",
                "ultrasound.montage_image_url",
                "ultrasound.image_url",
                "imaging.ultrasound_montage_image_url",
                "imaging.montage_image_url",
                "imaging.ultrasound_image_url",
                "images.ultrasound_montage",
                "ultrasound_montage_image_url",
                "montage_image_url",
                "ultrasound_image_url",
                "image_url",
                "images",
            ),
            ("ultrasound", "montage", "dcm", "image", "url"),
        ),
        "classify_fetal_ultrasound_image": (
            "ultrasound_image_url",
            (
                "ultrasound.ultrasound_image_url",
                "ultrasound.image_url",
                "imaging.ultrasound_image_url",
                "ultrasound_image_url",
                "image_url",
                "images",
            ),
            ("ultrasound", "dcm", "image", "url"),
        ),
        "localize_fetal_region_ellipse": (
            "ultrasound_image_url",
            (
                "ultrasound.ultrasound_image_url",
                "ultrasound.image_url",
                "imaging.ultrasound_image_url",
                "ultrasound_image_url",
                "image_url",
                "images",
            ),
            ("ultrasound", "fetal", "ellipse", "segment", "胎儿", "椭圆", "image", "url"),
        ),
        "classify_fetal_ultrasound_plane": (
            "ultrasound_image_url",
            (
                "ultrasound.ultrasound_image_url",
                "ultrasound.image_url",
                "imaging.ultrasound_image_url",
                "ultrasound_image_url",
                "image_url",
                "images",
            ),
            ("ultrasound", "dcm", "image", "url"),
        ),
        "measure_fetal_head_circumference": (
            "ultrasound_image_url",
            (
                "ultrasound.ultrasound_image_url",
                "ultrasound.image_url",
                "imaging.ultrasound_image_url",
                "ultrasound_image_url",
                "dicom_image_url",
                "image_url",
                "images",
            ),
            ("ultrasound", "dcm", "head", "hc", "image", "url"),
        ),
    }

    montage_tasks = {"amniotic_fluid_volume", "umbilical_cord_abnormality", "postpartum_hemorrhage_risk"}
    spec = image_specs.get("generate_ultrasound_report" if task_name in montage_tasks else task_name)
    if spec:
        required_key, paths, prefer = spec
        if _is_empty(arguments.get(required_key)):
            image_url = first_from_paths(paths, prefer)
            if image_url:
                arguments[required_key] = image_url

    if task_name == "measure_fetal_head_circumference":
        image_url = _resolve_head_circumference_image_url(arguments)
        if image_url and _looks_like_dicom_url(image_url):
            arguments.setdefault("dicom_image_url", image_url)
        pixel_size = _resolve_pixel_size_mm(arguments)
        if pixel_size is not None:
            arguments.setdefault("pixel_size_mm", pixel_size)

    return arguments


def _map_ctg_arguments(
    task_name: str,
    arguments: dict[str, Any],
    case_brief: CaseBrief,
    context: dict[str, Any],
) -> dict[str, Any]:
    fallback_ctg = _ctg_from_context(context)
    for key in (
        "image_path",
        "ctg_image_path",
        "fhr_sequence",
        "toco_sequence",
        "static_features",
        "sample_metadata",
        "ctg_summary",
        "ctg_windows",
        "ctg_text_features",
        "admission_time",
    ):
        if _is_empty(arguments.get(key)) and not _is_empty(fallback_ctg.get(key)):
            arguments[key] = fallback_ctg[key]
    arguments.setdefault(
        "static_features", _value_from_path(context, "structured_evidence.delivery.static_features") or {}
    )
    if task_name == "time_series_task9":
        arguments.setdefault("sample_id", case_brief.case_id)
        arguments.setdefault("patient_id", _patient_id(case_brief))
        arguments.setdefault("ctg_start_time", _first_iso_time(context) or _default_time())
        arguments.setdefault(
            "ctg_text_features",
            _json_text(_value_from_path(context, "structured_evidence.ctg.features") or {}, max_chars=1000),
        )
    return arguments


def _ctg_from_context(context: dict[str, Any]) -> dict[str, Any]:
    candidates = [
        _value_from_path(context, "structured_evidence.ctg"),
        _value_from_path(context, "structured_evidence.time_series.ctg"),
    ]
    for item in context.get("evidence_items") or []:
        if not isinstance(item, dict):
            continue
        if item.get("evidence_type") != "ctg":
            continue
        candidates.extend(_candidate_variants(item.get("content")))
        candidates.extend(_candidate_variants(item.get("summary")))

    mapped: dict[str, Any] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        raw_ctg = candidate.get("ctg")
        ctg: dict[str, Any] = raw_ctg if isinstance(raw_ctg, dict) else candidate
        raw_ts = candidate.get("time_series")
        nested = raw_ts.get("ctg") if isinstance(raw_ts, dict) else None
        if isinstance(nested, dict):
            ctg = {**nested, **ctg}

        image_path = _first_non_empty(
            ctg.get("image_path"),
            ctg.get("ctg_image_path"),
            (ctg.get("image_paths") or [None])[0] if isinstance(ctg.get("image_paths"), list) else None,
        )
        if not _is_empty(image_path):
            mapped.setdefault("image_path", str(image_path))
            mapped.setdefault("ctg_image_path", str(image_path))

        fhr = _number_list(_first_non_empty(ctg.get("fhr_sequence"), ctg.get("fhr")))
        toco = _number_list(_first_non_empty(ctg.get("toco_sequence"), ctg.get("toco")))
        if fhr:
            mapped.setdefault("fhr_sequence", fhr)
        if toco:
            mapped.setdefault("toco_sequence", toco)
        if isinstance(ctg.get("static_features"), dict):
            mapped.setdefault("static_features", ctg["static_features"])
        elif isinstance(ctg.get("features"), dict):
            mapped.setdefault("static_features", ctg["features"])
        for key in ("sample_metadata", "ctg_summary", "ctg_windows", "ctg_text_features", "admission_time"):
            if not _is_empty(ctg.get(key)):
                mapped.setdefault(key, ctg[key])
    if _is_empty(mapped.get("image_path")):
        image_path = _first_url(context, prefer=("ctg", "image", "path", "png"), strict=False)
        if image_path:
            mapped.setdefault("image_path", image_path)
            mapped.setdefault("ctg_image_path", image_path)
    return mapped


def _map_vitals_arguments(arguments: dict[str, Any], case_brief: CaseBrief, context: dict[str, Any]) -> dict[str, Any]:
    arguments.setdefault("sample_id", case_brief.case_id)
    arguments.setdefault("patient_id", _patient_id(case_brief))
    image_path = _first_non_empty(
        _first_url(
            _value_from_path(context, "structured_evidence.vitals"), prefer=("image", "path", "png"), strict=False
        ),
        _first_url(
            _value_from_path(context, "structured_evidence.images"),
            prefer=("vital", "image", "path", "png"),
            strict=False,
        ),
        _first_url(context, prefer=("vital", "image", "path", "png"), strict=False),
    )
    if image_path:
        arguments.setdefault("image_path", image_path)
        arguments.setdefault("ctg_image_path", image_path)
    fallback = _series_from_context(
        context,
        roots=("vitals", "delivery", "neonate", "time_series"),
        fields=(
            "vital_times",
            "sbp_values",
            "dbp_values",
            "pulse_values",
            "gestational_age",
            "birth_weight",
            "static_features",
            "sample_metadata",
            "vital_summary",
            "messages",
        ),
    )
    for key, value in fallback.items():
        if _is_empty(arguments.get(key)) and not _is_empty(value):
            arguments[key] = value
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    return arguments


def _map_delivery_mode_arguments(
    arguments: dict[str, Any], case_brief: CaseBrief, context: dict[str, Any]
) -> dict[str, Any]:
    arguments.setdefault("sample_id", case_brief.case_id)
    arguments.setdefault("patient_id", _patient_id(case_brief))
    fallback = _series_from_context(
        context,
        roots=("delivery",),
        fields=(
            "sequence_times",
            "sequence_values",
            "cervical_dilation_times",
            "cervical_dilation_values",
            "static_features",
            "sample_metadata",
            "messages",
        ),
    )
    if _is_empty(fallback.get("sequence_values")) and not _is_empty(fallback.get("cervical_dilation_values")):
        fallback["sequence_values"] = fallback["cervical_dilation_values"]
    if _is_empty(fallback.get("sequence_times")) and not _is_empty(fallback.get("cervical_dilation_times")):
        fallback["sequence_times"] = fallback["cervical_dilation_times"]
    for key, value in fallback.items():
        if (
            key in {"sequence_times", "sequence_values", "static_features", "sample_metadata"}
            and _is_empty(arguments.get(key))
            and not _is_empty(value)
        ):
            arguments[key] = value
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    return arguments


def _map_bleeding_arguments(
    arguments: dict[str, Any], case_brief: CaseBrief, context: dict[str, Any]
) -> dict[str, Any]:
    arguments.setdefault("sample_id", case_brief.case_id)
    arguments.setdefault("patient_id", _patient_id(case_brief))
    fallback = _series_from_context(
        context,
        roots=("delivery", "vitals", "time_series"),
        fields=(
            "bleeding_times",
            "bleeding_values",
            "cervical_dilation_times",
            "cervical_dilation_values",
            "vital_times",
            "sbp_values",
            "dbp_values",
            "pulse_values",
            "respiration_values",
            "static_features",
            "sample_metadata",
            "history_end_time",
            "messages",
        ),
    )
    for key, value in fallback.items():
        if _is_empty(arguments.get(key)) and not _is_empty(value):
            arguments[key] = value
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    return arguments


def _map_bilirubin_arguments(
    arguments: dict[str, Any], case_brief: CaseBrief, context: dict[str, Any]
) -> dict[str, Any]:
    arguments.setdefault("sample_id", case_brief.case_id)
    arguments.setdefault("patient_id", _patient_id(case_brief))
    fallback = _series_from_context(
        context,
        roots=("neonate", "labs"),
        fields=("sequence_times", "sequence_values", "bilirubin_values", "messages"),
    )
    if _is_empty(fallback.get("sequence_values")) and not _is_empty(fallback.get("bilirubin_values")):
        fallback["sequence_values"] = fallback["bilirubin_values"]
    if _is_empty(fallback.get("bilirubin_values")) and not _is_empty(fallback.get("sequence_values")):
        fallback["bilirubin_values"] = fallback["sequence_values"]
    for key, value in fallback.items():
        if _is_empty(arguments.get(key)) and not _is_empty(value):
            arguments[key] = value
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    return arguments


def _map_growth_arguments(arguments: dict[str, Any], case_brief: CaseBrief, context: dict[str, Any]) -> dict[str, Any]:
    arguments.setdefault("sample_id", case_brief.case_id)
    arguments.setdefault("patient_id", _patient_id(case_brief))
    fallback = _series_from_context(
        context,
        roots=("neonate", "growth", "time_series"),
        fields=(
            "age_days",
            "weight_values",
            "length_height_values",
            "height_values",
            "length_values",
            "head_circumference_values",
            "hc_values",
            "target_age_days",
            "delta_days",
            "sex",
            "country",
            "messages",
        ),
    )
    if _is_empty(fallback.get("length_height_values")):
        fallback["length_height_values"] = _first_non_empty(
            fallback.get("height_values"), fallback.get("length_values")
        )
    if _is_empty(fallback.get("head_circumference_values")):
        fallback["head_circumference_values"] = fallback.get("hc_values")
    for key, value in fallback.items():
        if (
            key in TASK_SCHEMAS["time_series_task12"]["required"]
            and _is_empty(arguments.get(key))
            and not _is_empty(value)
        ):
            arguments[key] = value
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    arguments.setdefault("sex", str(_find_scalar(context, ("sex", "鎬у埆")) or "unknown"))
    arguments.setdefault("country", str(_find_scalar(context, ("country", "鍥藉")) or "China"))
    if arguments.get("age_days"):
        last_age = float(arguments["age_days"][-1])
        arguments.setdefault("target_age_days", last_age + 30)
        arguments.setdefault("delta_days", 30)
    return arguments


def _map_generic_sequence_arguments(
    task_name: str, arguments: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any]:
    raw_payload = _generic_sequence_raw_payload(context, task_name)
    if isinstance(raw_payload, dict):
        for key in (
            "sequence_times",
            "sequence_values",
            "static_features",
            "feature_summary",
            "sample_metadata",
            "messages",
        ):
            if key in raw_payload and _is_empty(arguments.get(key)):
                arguments[key] = raw_payload[key]
        sequence = _generic_sequence_from_payload(task_name, raw_payload)
        if sequence and (
            task_name in {"time_series_task1", "time_series_task4"} or _is_empty(arguments.get("sequence"))
        ):
            arguments["sequence"] = sequence
    if _is_empty(arguments.get("sequence")):
        sequence = _generic_sequence_from_context(context, task_name)
        if sequence:
            arguments["sequence"] = sequence
    messages = _source_messages_from_context(context)
    if messages and _is_empty(arguments.get("messages")):
        arguments["messages"] = messages
    return arguments


def _generic_sequence_raw_payload(context: dict[str, Any], task_name: str | None = None) -> dict[str, Any]:
    structured = context.get("structured_evidence") or {}
    candidates = [
        _value_from_path(structured, "evaluation_hint.source_payload"),
    ]
    if task_name == "time_series_task1":
        candidates.append(_value_from_path(structured, "labs.glucose_related"))
    elif task_name == "time_series_task4":
        candidates.append(_value_from_path(structured, "ultrasound.fetal_growth_or_umbilical_artery_followup"))
    else:
        candidates.extend(
            [
                _value_from_path(structured, "labs.glucose_related"),
                _value_from_path(structured, "ultrasound.fetal_growth_or_umbilical_artery_followup"),
            ]
        )
    candidates.append(_value_from_path(structured, "time_series.raw"))
    for candidate in candidates:
        if isinstance(candidate, dict) and not _is_empty(candidate):
            return candidate
    return {}


def _generic_sequence_from_payload(task_name: str, payload: dict[str, Any]) -> list[list[float]]:
    sequence = payload.get("sequence")
    matrix = _numeric_matrix(sequence)
    expected_width = {
        "time_series_task1": 4,
        "time_series_task2": 10,
        "time_series_task3": 7,
        "time_series_task4": 8,
    }.get(task_name)
    if matrix and (expected_width is None or all(len(row) == expected_width for row in matrix)):
        return matrix
    if expected_width is not None:
        nested = _find_numeric_matrix_by_width(payload, expected_width)
        if nested:
            return nested
    return []


def _source_messages_from_context(context: dict[str, Any]) -> list[dict[str, Any]]:
    structured = context.get("structured_evidence") or {}
    messages = _value_from_path(structured, "evaluation_hint.source_messages")
    if not isinstance(messages, list):
        return []
    return [message for message in messages if isinstance(message, dict)]


def _series_from_context(
    context: dict[str, Any],
    *,
    roots: tuple[str, ...],
    fields: tuple[str, ...],
) -> dict[str, Any]:
    candidates: list[Any] = []
    structured = context.get("structured_evidence") or {}
    for root in roots:
        value = _value_from_path(structured, root)
        if not _is_empty(value):
            candidates.extend(_candidate_variants(value))
    for item in context.get("evidence_items") or []:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not _is_empty(content):
            candidates.extend(_candidate_variants(content))
        summary = item.get("summary")
        if not _is_empty(summary):
            candidates.extend(_candidate_variants(summary))
        if isinstance(content, dict):
            for root in roots:
                nested = content.get(root)
                if not _is_empty(nested):
                    candidates.extend(_candidate_variants(nested))

    mapped: dict[str, Any] = {}
    for field in fields:
        value = _find_field_value(candidates, field)
        if _is_empty(value):
            continue
        if field.endswith("_times") or field in {"sequence_times", "vital_times", "bleeding_times"}:
            values = _string_list(value)
            if values:
                mapped[field] = values
        elif field in {"sex", "country", "history_end_time"}:
            if not isinstance(value, (dict, list)):
                mapped[field] = str(value)
        elif field in {"static_features", "sample_metadata", "vital_summary", "ctg_summary"}:
            if isinstance(value, dict):
                mapped[field] = value
        elif field in {"ctg_windows", "messages"}:
            if isinstance(value, list):
                mapped[field] = value
        elif field in {"gestational_age", "birth_weight", "target_age_days", "delta_days"}:
            number = _number(value)
            if number is not None:
                mapped[field] = number
        else:
            num_values = _number_list(value)
            if num_values:
                mapped[field] = num_values
    return mapped


def _generic_sequence_from_context(context: dict[str, Any], task_name: str) -> list[list[float]]:
    expected_widths = {
        "time_series_task1": 4,
        "time_series_task2": 10,
        "time_series_task3": 7,
        "time_series_task4": 8,
    }
    expected_width = expected_widths.get(task_name)
    candidates: list[Any] = [
        _value_from_path(context, "structured_evidence.time_series.sequence"),
        _value_from_path(context, "structured_evidence.vitals.sequence"),
        _value_from_path(context, "structured_evidence.ultrasound.sequence"),
    ]
    for item in context.get("evidence_items") or []:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not _is_empty(content):
            candidates.extend(_candidate_variants(content))
            candidates.append(_value_from_path(content, "time_series.sequence"))
            candidates.append(_value_from_path(content, "vitals.sequence"))
            candidates.append(_value_from_path(content, "ultrasound.sequence"))
            candidates.append(_value_from_path(content, "sequence"))
        if not _is_empty(item.get("summary")):
            candidates.extend(_candidate_variants(item.get("summary")))

    for candidate in candidates:
        matrix = _numeric_matrix(candidate)
        if matrix and (expected_width is None or all(len(row) == expected_width for row in matrix)):
            return matrix
        if expected_width is not None:
            nested = _find_numeric_matrix_by_width(candidate, expected_width)
            if nested:
                return nested
            sequence = _find_field_value([candidate], "sequence")
            matrix = _numeric_matrix(sequence)
            if matrix and all(len(row) == expected_width for row in matrix):
                return matrix
    return []


def _find_field_value(candidates: list[Any], field: str) -> Any:
    aliases = {
        "sequence_times": ("sequence_times", "times", "time"),
        "vital_times": ("vital_times", "sequence_times", "times"),
        "bleeding_times": ("bleeding_times", "sequence_times", "times"),
        "bleeding_values": ("bleeding_values", "blood_loss_values", "values", "sequence_values"),
        "sequence_values": ("sequence_values", "values"),
        "bilirubin_values": ("bilirubin_values", "tbil_values", "sequence_values", "values"),
        "length_height_values": ("length_height_values", "height_values", "length_values"),
        "head_circumference_values": ("head_circumference_values", "hc_values"),
        "gestational_age": ("gestational_age", "gestational_age_weeks"),
        "birth_weight": ("birth_weight", "birth_weight_grams", "babyWeight", "baby_weight"),
    }.get(field, (field,))
    for candidate in candidates:
        for alias in aliases:
            value = _value_from_path(candidate, alias) if isinstance(candidate, dict) else None
            if _is_empty(value):
                value = _find_scalar_or_collection(candidate, alias)
            if not _is_empty(value):
                return value
    return None


def _find_scalar_or_collection(value: Any, key: str) -> Any:
    lowered = key.lower()
    for node in _iter_nodes(value):
        if not isinstance(node, dict):
            continue
        for item_key, item_value in node.items():
            if str(item_key).lower() == lowered and not _is_empty(item_value):
                return item_value
    return None


def _numeric_matrix(value: Any) -> list[list[float]]:
    if not isinstance(value, list):
        return []
    matrix: list[list[float]] = []
    for row in value:
        if isinstance(row, list):
            numbers = [_number(item) for item in row]
            clean = [float(item) for item in numbers if item is not None]
            if clean:
                matrix.append(clean)
        elif isinstance(row, dict):
            numbers = [_number(item) for item in row.values()]
            clean = [float(item) for item in numbers if item is not None]
            if clean:
                matrix.append(clean)
    return matrix


def _find_numeric_matrix_by_width(value: Any, width: int) -> list[list[float]]:
    for node in _iter_nodes(value):
        matrix = _numeric_matrix(node)
        if matrix and all(len(row) == width for row in matrix):
            return matrix
    return []


def _candidate_variants(value: Any) -> list[Any]:
    if _is_empty(value):
        return []
    variants = [value]
    parsed = _parse_first_json(value) if isinstance(value, str) else None
    if not _is_empty(parsed):
        variants.append(parsed)
    return variants


def _parse_first_json(value: str) -> Any:
    text = str(value or "")
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            parsed, _end = decoder.raw_decode(text[start:])
            return parsed
        except Exception:
            continue
    return None


def _extract_glucose_sequence(context: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in _records_from_value(_value_from_path(context, "structured_evidence.labs") or {}, "labs"):
        item_text = str(
            record.get("testItemName") or record.get("item_name") or record.get("testItemCode") or ""
        ).lower()
        if not any(term in item_text for term in ("glucose", "ogtt", "hba1c")):
            continue
        if any(term in item_text for term in ("g6pd", "g-6-pd")):
            continue
        value = _number(record.get("testResult") or record.get("result"))
        if value is None:
            continue
        records.append(
            {
                "time": _first_non_empty(
                    record.get("report_time"),
                    _date_from_text(str(record.get("source") or "")),
                    _default_time(len(records)),
                ),
                "value": value,
                "item": str(record.get("testItemName") or record.get("item_name") or record.get("testItemCode") or ""),
            }
        )
    return records[:50]


def _extract_fetal_growth_sequence(context: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for node in _iter_nodes(_value_from_path(context, "structured_evidence.images.prenatal") or []):
        if not isinstance(node, dict):
            continue
        measurement_text = str(node.get("measurementFindings") or "")
        if not measurement_text:
            continue
        record: dict[str, Any] = {
            "time": str(node.get("examTime") or node.get("imageCreateTime") or _default_time(len(records))),
        }
        for field, names in {
            "bpd": ("BPD",),
            "hc": ("澶村洿", "HC"),
            "ac": ("鑵瑰洿", "AC"),
            "fl": ("FL",),
        }.items():
            value = _number_after_any(measurement_text, names)
            if value is not None:
                record[field] = value
        if len(record) > 1:
            records.append(record)
    return records[-20:]


def _extract_umbilical_artery_sequence(context: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    image_sources = [
        _value_from_path(context, "structured_evidence.images.prenatal"),
        _value_from_path(context, "structured_evidence.images.ultrasound"),
    ]
    for source in image_sources:
        for node in _iter_nodes(source or []):
            if not isinstance(node, dict):
                continue
            measurement_text = str(node.get("measurementFindings") or node.get("examConclusion") or "")
            if not measurement_text:
                continue
            record: dict[str, Any] = {
                "time": str(node.get("examTime") or node.get("imageCreateTime") or _default_time(len(records))),
            }
            for field, names in {
                "sd": ("S/D", "s/d"),
                "pi": ("PI",),
                "ri": ("RI",),
            }.items():
                value = _number_after_any(measurement_text, names)
                if value is not None:
                    record[field] = value
            if len(record) > 1:
                records.append(record)
    return records[-20:]


def _number_after_any(text: str, names: tuple[str, ...]) -> float | None:
    for name in names:
        match = re.search(re.escape(name) + r"[^0-9.-]{0,12}(-?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
        if match:
            return _number(match.group(1))
    return None


def _extract_gdm_lab(context: dict[str, Any]) -> dict[str, Any]:
    labs = _value_from_path(context, "structured_evidence.labs") or {}
    lab: dict[str, Any] = {}
    ogtt = _first_non_empty(
        _value_from_path(labs, "ogtt"),
        _find_by_keywords(labs, ("ogtt", "glucose")),
    )
    if isinstance(ogtt, dict):
        panel = {}
        for target, keys in {
            "fasting": ("fasting", "0h", "绌鸿吂"),
            "1h": ("1h", "one_hour", "涓€灏忔椂", "1灏忔椂"),
            "2h": ("2h", "two_hour"),
            "3h": ("3h", "three_hour"),
        }.items():
            value = _first_number_by_keys(ogtt, keys)
            if value is not None:
                panel[target] = value
        if panel:
            lab["OGTT_75g"] = panel
    elif ogtt:
        lab["OGTT"] = ogtt

    hba1c = _first_number_by_keys(labs, ("hba1c", "HbA1c"))
    if hba1c is not None:
        lab["HbA1c"] = hba1c
    matched_records = _select_lab_records_by_terms(
        labs,
        ("ogtt", "glucose", "hba1c", "insulin", "c-peptide", "血糖", "葡萄糖", "糖化", "胰岛素", "c肽"),
    )
    if matched_records:
        lab["records"] = matched_records[:80]
    return lab


def _extract_lab_records(evidence_items: list[EvidenceItem]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in evidence_items:
        if item.evidence_type != "labs":
            continue
        records.extend(_records_from_value(item.content, item.source_path))
    return records[:300]


def _records_from_value(value: Any, path: str) -> list[dict[str, Any]]:
    if isinstance(value, list):
        records = []
        for index, item in enumerate(value):
            records.extend(_records_from_value(item, f"{path}[{index}]"))
        return records
    if isinstance(value, dict):
        item_name = value.get("item_name") or value.get("testItemName") or value.get("itemName") or value.get("name")
        result = _first_non_empty(
            value.get("result"),
            value.get("testResult"),
            value.get("value"),
            value.get("result_num"),
            value.get("result_text"),
        )
        if item_name and result not in (None, "", [], {}):
            return [_lab_record(item_name, result, path, value)]

        records = []
        for key, item in value.items():
            if key in {"index", "index_prompt", "selected_index"}:
                continue
            if isinstance(item, (dict, list)):
                records.extend(_records_from_value(item, f"{path}.{key}"))
            elif item not in (None, "", [], {}):
                records.append(_lab_record(str(key), item, path, {}))
        return records
    if value not in (None, "", [], {}):
        return [_lab_record(path.split(".")[-1], value, path, {})]
    return []


def _select_lab_records_by_terms(value: Any, terms: tuple[str, ...]) -> list[dict[str, Any]]:
    records = _records_from_value(value, "structured.labs")
    selected = []
    lowered_terms = tuple(term.lower() for term in terms)
    for record in records:
        haystack = _json_text(record, max_chars=1200).lower()
        if any(term in haystack for term in lowered_terms):
            selected.append(record)
    return selected


def _lab_record(item_name: Any, result: Any, path: str, source: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_name": str(item_name),
        "result": str(result),
        "unit": _to_text(source.get("unit")),
        "reference_range": _to_text(source.get("referenceRange") or source.get("reference_range")),
        "abnormal_flag": _to_text(source.get("abnormalFlag") or source.get("abnormal_flag") or source.get("flag")),
        "report_time": _to_text(source.get("reportDt") or source.get("reportDate") or source.get("report_time")),
        "source": path,
    }


def _extract_drug_names(context: dict[str, Any]) -> list[str]:
    drugs = _value_from_path(context, "structured_evidence.drugs")
    names: list[str] = []
    if isinstance(drugs, list):
        for item in drugs:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                names.extend(_string_list(item.get("orderName") or item.get("drug_name") or item.get("name")))
    elif isinstance(drugs, str):
        names.extend(re.split(r"[,锛屻€?\s]+", drugs))

    if not names:
        for node in _iter_nodes(context):
            if isinstance(node, dict):
                for key, value in node.items():
                    if any(term in str(key).lower() for term in ("drug", "medication", "ordername")):
                        names.extend(_string_list(value))
    cleaned = [name.strip() for name in names if _is_probable_drug_name(name)]
    return list(dict.fromkeys(cleaned))[:20]


VITAL_SBP_KEYS = ("sbp", "sbp_values", "systolic", "收缩压", "鏀剁缉鍘?")
VITAL_DBP_KEYS = ("dbp", "dbp_values", "diastolic", "舒张压", "鑸掑紶鍘?")
VITAL_PULSE_KEYS = ("pulse", "pulse_values", "heart_rate", "脉搏", "心率", "鑴夋悘", "蹇冪巼")
VITAL_RESPIRATION_KEYS = ("respiration", "respiration_values", "rr", "呼吸", "鍛煎惛")


def _extract_vitals(context: dict[str, Any]) -> list[dict[str, Any]]:
    sequence_data_vitals = _extract_vitals_from_sequence_data(context)
    if sequence_data_vitals:
        return sequence_data_vitals

    for direct in (
        _value_from_path(context, "structured_evidence.time_series.vitals"),
        _value_from_path(context, "structured_evidence.vitals.sequence"),
        _value_from_path(context, "structured_evidence.vitals.blood_pressure"),
    ):
        vitals = _vitals_from_series(direct)
        if vitals:
            return vitals

    collected_vitals: list[dict[str, Any]] = []
    for node in _iter_nodes(context):
        if not isinstance(node, dict):
            continue
        sbp = _first_number_by_keys(node, VITAL_SBP_KEYS)
        dbp = _first_number_by_keys(node, VITAL_DBP_KEYS)
        pulse = _first_number_by_keys(node, VITAL_PULSE_KEYS)
        if sbp is None and dbp is None and pulse is None:
            bp = node.get("bp") or node.get("blood_pressure")
            if isinstance(bp, str):
                match = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", bp)
                if match:
                    sbp, dbp = float(match.group(1)), float(match.group(2))
        if sbp is None and dbp is None and pulse is None:
            continue
        collected_vitals.append(
            {
                "time": _first_iso_time(node) or _default_time(len(collected_vitals)),
                "sbp": sbp,
                "dbp": dbp,
                "pulse": pulse,
                "respiration": _first_number_by_keys(node, VITAL_RESPIRATION_KEYS),
            }
        )
    collected_vitals.sort(key=lambda item: str(item.get("time") or ""))
    return collected_vitals[-100:]


def _extract_vitals_from_sequence_data(context: dict[str, Any]) -> list[dict[str, Any]]:
    for node in _iter_nodes(context):
        if not isinstance(node, dict):
            continue
        sequence_data = node.get("sequenceData") or node.get("sequence_data")
        if sequence_data is None and _looks_like_vital_sequence_data(node):
            sequence_data = node
        vitals = _vitals_from_series(sequence_data)
        if vitals:
            return vitals
    return []


def _looks_like_vital_sequence_data(value: dict[str, Any]) -> bool:
    if not value:
        return False
    channel_hits = 0
    for key in value:
        key_text = str(key).lower()
        if any(name.lower() in key_text for name in VITAL_SBP_KEYS + VITAL_DBP_KEYS + VITAL_PULSE_KEYS):
            channel_hits += 1
    return channel_hits >= 2


def _vitals_from_series(series: Any) -> list[dict[str, Any]]:
    if not isinstance(series, dict):
        return []
    sbp_times, sbp = _series_channel(series, VITAL_SBP_KEYS)
    dbp_times, dbp = _series_channel(series, VITAL_DBP_KEYS)
    pulse_times, pulse = _series_channel(series, VITAL_PULSE_KEYS)
    resp_times, respiration = _series_channel(series, VITAL_RESPIRATION_KEYS)
    times = sbp_times or dbp_times or pulse_times or resp_times
    max_len = max(len(sbp), len(dbp), len(pulse), len(times), 0)
    vitals: list[dict[str, Any]] = []
    for index in range(max_len):
        sbp_value = sbp[index] if index < len(sbp) else None
        dbp_value = dbp[index] if index < len(dbp) else None
        pulse_value = pulse[index] if index < len(pulse) else None
        if sbp_value is None or dbp_value is None or pulse_value is None:
            continue
        vitals.append(
            {
                "time": times[index] if index < len(times) else _default_time(index),
                "sbp": sbp_value,
                "dbp": dbp_value,
                "pulse": pulse_value,
                "respiration": respiration[index] if index < len(respiration) else None,
            }
        )
    vitals.sort(key=lambda item: str(item.get("time") or ""))
    return vitals[-200:]


def _series_channel(series: Any, names: tuple[str, ...]) -> tuple[list[str], list[float]]:
    if not isinstance(series, dict):
        return [], []
    lowered = {str(key).lower(): value for key, value in series.items()}
    for name in names:
        value = series.get(name)
        if value is None:
            value = lowered.get(name.lower())
        times, values = _channel_times_values(value)
        if values:
            return times, values
    for value in series.values():
        if isinstance(value, dict):
            times, values = _series_channel(value, names)
            if values:
                return times, values
    return [], []


def _channel_times_values(value: Any) -> tuple[list[str], list[float]]:
    if isinstance(value, dict):
        times = _string_list(value.get("time") or value.get("times") or value.get("recordTime"))
        values = _number_list(value.get("valueList") or value.get("values") or value.get("value"))
        return times, values
    return [], _number_list(value)


def _extract_times_values(context: dict[str, Any], keywords: tuple[str, ...]) -> tuple[list[str], list[float]]:
    for node in _iter_nodes(context):
        if not isinstance(node, dict):
            continue
        indicator = str(node.get("indicatorName") or node.get("indicator_name") or "")
        if indicator and any(keyword.lower() in indicator.lower() for keyword in keywords):
            value = _number(node.get("value"))
            if value is not None:
                return [str(node.get("recordTime") or node.get("time") or _default_time())], [value]
            continue
        node_text = _json_text(node, max_chars=2000).lower()
        if not any(keyword.lower() in node_text for keyword in keywords):
            continue
        times = _first_string_list_by_keys(node, ("times", "sequence_times", "time", "recordTime", "鏃堕棿"))
        values = _first_number_list_by_keys(node, ("values", "valueList", "sequence_values", "value", *keywords))
        if not values:
            value = _first_number_by_keys(node, ("value", *keywords))
            if value is not None:
                values = [value]
        if values:
            if not times or len(times) != len(values):
                times = [_default_time(index) for index in range(len(values))]
            return times, values
    return [], []


def _extract_bilirubin_times_values(context: dict[str, Any]) -> tuple[list[str], list[float]]:
    records = _records_from_value(_value_from_path(context, "structured_evidence.labs") or {}, "structured.labs")
    for item in context.get("evidence_items") or []:
        if not isinstance(item, dict) or item.get("evidence_type") != "labs":
            continue
        records.extend(_records_from_value(item.get("content"), str(item.get("source_path") or "evidence.labs")))

    selected: list[tuple[str, float]] = []
    for record in records:
        text = _json_text(record, max_chars=1200).lower()
        if "bilirubin" not in text and "tbil" not in text:
            continue
        if "dbil" in text or "ibil" in text:
            continue
        if "neonatal" not in text and "newborn" not in text:
            continue
        value = _number(record.get("result"))
        if value is None:
            continue
        time_text = _first_non_empty(
            record.get("report_time"),
            _date_from_text(str(record.get("source") or "")),
            _default_time(len(selected)),
        )
        selected.append((str(time_text), value))

    if not selected:
        return [], []
    selected = list(dict.fromkeys(selected))
    selected.sort(key=lambda item: item[0])
    return [item[0] for item in selected], [item[1] for item in selected]


def _extract_cervical_dilation_times_values(context: dict[str, Any]) -> tuple[list[str], list[float]]:
    records: list[tuple[str, float]] = []
    for node in _iter_nodes(context):
        if not isinstance(node, dict):
            continue
        indicator = str(node.get("indicatorName") or node.get("indicator_name") or "")
        if "瀹彛" not in indicator and "dilation" not in indicator.lower():
            continue
        value = _number(node.get("value"))
        if value is None:
            continue
        records.append((str(node.get("recordTime") or node.get("time") or _default_time(len(records))), value))
    if not records:
        return [], []
    records.sort(key=lambda item: item[0])
    return [item[0] for item in records], [item[1] for item in records]


def _find_urls(value: Any, prefer: tuple[str, ...] = (), *, strict: bool = False) -> list[str]:
    preferred: list[str] = []
    fallback: list[str] = []
    for node in _iter_nodes(value):
        if isinstance(node, str) and _looks_like_url_or_path(node):
            fallback.append(node)
        elif isinstance(node, dict):
            for key, item in node.items():
                key_matches = not prefer or any(term.lower() in str(key).lower() for term in prefer)
                strings = _string_list(item)
                urls = [text for text in strings if _looks_like_url_or_path(text)]
                if key_matches:
                    preferred.extend(urls)
                else:
                    fallback.extend(urls)
    if strict and prefer:
        return list(dict.fromkeys(preferred))
    return list(dict.fromkeys(preferred + fallback))


def _first_url(value: Any, prefer: tuple[str, ...] = (), *, strict: bool = False) -> str:
    urls = _find_urls(value, prefer=prefer, strict=strict)
    return urls[0] if urls else ""


def _looks_like_url_or_path(value: str) -> bool:
    lowered = value.lower().strip()
    image_suffixes = (".jpg", ".jpeg", ".png", ".bmp", ".dcm", ".nii", ".nii.gz")
    return lowered.startswith(("http://", "https://", "file://")) or lowered.endswith(image_suffixes)


def _looks_like_dicom_url(value: str) -> bool:
    lowered = value.lower()
    return ".dcm" in lowered or "%2edcm" in lowered or "dicom" in lowered


def _normalize_dicom_series_urls(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item or "").strip()]


def _resolve_head_circumference_image_url(arguments: dict[str, Any]) -> str:
    image_url = str(arguments.get("ultrasound_image_url") or "").strip()
    if image_url:
        return image_url
    dicom_image_url = str(arguments.get("dicom_image_url") or "").strip()
    if dicom_image_url:
        return dicom_image_url
    dicom_series_urls = _normalize_dicom_series_urls(arguments.get("dicom_series_urls"))
    return dicom_series_urls[0] if dicom_series_urls else ""


def _resolve_pixel_size_mm(arguments: dict[str, Any]) -> float | None:
    explicit = _positive_number(arguments.get("pixel_size_mm"))
    if explicit is not None:
        return explicit

    image_url = _resolve_head_circumference_image_url(arguments)
    candidate_urls = [image_url, *_normalize_dicom_series_urls(arguments.get("dicom_series_urls"))]
    seen: set[str] = set()
    for candidate_url in candidate_urls:
        if not candidate_url or candidate_url in seen:
            continue
        seen.add(candidate_url)
        pixel_size = _extract_pixel_size_from_dicom_url(candidate_url)
        if pixel_size is not None:
            return pixel_size

    if image_url:
        return _extract_pixel_size_from_image_scale(image_url, _positive_number(arguments.get("scale_bar_length_mm")))
    return None


def _has_head_circumference_pixel_size_source(arguments: dict[str, Any]) -> bool:
    if _positive_number(arguments.get("pixel_size_mm")) is not None:
        return True
    candidate_urls = [
        _resolve_head_circumference_image_url(arguments),
        *_normalize_dicom_series_urls(arguments.get("dicom_series_urls")),
    ]
    if any(candidate_url and _looks_like_dicom_url(candidate_url) for candidate_url in candidate_urls):
        return True
    return _positive_number(arguments.get("scale_bar_length_mm")) is not None


def _resolve_materialize_uri() -> Any:
    for mod_name in (
        "clinmaia.inference.cv.cv_tool_functions",
        "unified_inference_service.cv_tools.cv_tool_functions",
    ):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "_materialize_uri", None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


def _extract_pixel_size_from_dicom_url(image_url: str) -> float | None:
    if not _looks_like_dicom_url(image_url):
        return None
    try:
        pydicom = importlib.import_module("pydicom")
        _materialize_uri = _resolve_materialize_uri()
        if _materialize_uri is None:
            return None
    except Exception:
        return None
    try:
        local_path = _materialize_uri(image_url, suffix=".dcm")
        dataset = pydicom.dcmread(local_path, stop_before_pixels=True, force=True)
    except Exception:
        return None
    return _pixel_size_from_pixel_spacing(dataset) or _pixel_size_from_ultrasound_regions(dataset)


def _pixel_size_from_pixel_spacing(dataset: Any) -> float | None:
    spacing = getattr(dataset, "PixelSpacing", None) or getattr(dataset, "ImagerPixelSpacing", None)
    if spacing is None:
        return None
    try:
        return _mean_positive([_positive_number(item) for item in spacing])
    except TypeError:
        return _positive_number(spacing)


def _pixel_size_from_ultrasound_regions(dataset: Any) -> float | None:
    regions = getattr(dataset, "SequenceOfUltrasoundRegions", None)
    if not regions:
        return None
    candidates: list[float] = []
    for region in regions:
        x_delta = _positive_number(getattr(region, "PhysicalDeltaX", None))
        y_delta = _positive_number(getattr(region, "PhysicalDeltaY", None))
        x_scale = _unit_scale_to_mm(getattr(region, "PhysicalUnitsXDirection", None))
        y_scale = _unit_scale_to_mm(getattr(region, "PhysicalUnitsYDirection", None))
        values = []
        if x_delta is not None and x_scale is not None:
            values.append(x_delta * x_scale)
        if y_delta is not None and y_scale is not None:
            values.append(y_delta * y_scale)
        mean_value = _mean_positive(values)
        if mean_value is not None:
            candidates.append(mean_value)
    return _mean_positive(candidates)


def _unit_scale_to_mm(unit_code: Any) -> float | None:
    try:
        code = int(unit_code)
    except (TypeError, ValueError):
        return None
    if code == 3:
        return 10.0
    return None


def _positive_number(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and number > 0 else None


def _mean_positive(values: Sequence[float | None]) -> float | None:
    parsed = [value for value in values if value is not None and value > 0]
    if not parsed:
        return None
    return sum(parsed) / len(parsed)


def _extract_pixel_size_from_image_scale(image_url: str, scale_bar_length_mm: float | None) -> float | None:
    try:
        image = _load_scale_detection_image(image_url)
    except Exception:
        return None
    actual_length_mm = scale_bar_length_mm or _ocr_scale_text_mm(image)
    if actual_length_mm is None:
        return None
    pixel_length = _detect_scale_bar_pixel_length(image)
    if pixel_length is None or pixel_length <= 0:
        return None
    return actual_length_mm / pixel_length


def _load_scale_detection_image(image_url: str) -> Any:
    try:
        cv2 = importlib.import_module("cv2")
        _materialize_uri = _resolve_materialize_uri()
        if _materialize_uri is None:
            raise RuntimeError("CV materializer is not installed")
    except Exception as exc:
        raise RuntimeError("opencv-python is required to detect scale bars from images") from exc

    local_path = _materialize_uri(image_url)
    image = cv2.imread(local_path)
    if image is not None:
        return image

    try:
        import numpy as np
        from PIL import Image

        pil_image = Image.open(local_path).convert("RGB")
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise RuntimeError(f"cannot read image for scale-bar detection: {image_url}") from exc


def _ocr_scale_text_mm(image: Any) -> float | None:
    try:
        pytesseract = importlib.import_module("pytesseract")
    except Exception:
        return None
    try:
        text = pytesseract.image_to_string(image, config="--psm 6")
    except Exception:
        return None
    return _scale_text_to_mm(text)


def _scale_text_to_mm(text: str) -> float | None:
    if not text:
        return None
    normalized = text
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(mm|cm)", normalized, flags=re.IGNORECASE)
    candidates: list[float] = []
    for raw_value, raw_unit in matches:
        value = _positive_number(raw_value)
        if value is None:
            continue
        if raw_unit.lower() == "cm":
            value *= 10.0
        candidates.append(value)
    return min(candidates) if candidates else None


def _detect_scale_bar_pixel_length(image: Any) -> float | None:
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    threshold_value = max(180, int(np.percentile(gray, 97)))
    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
    masks = [
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel),
    ]

    candidates: list[tuple[float, float]] = []
    min_length = max(25, min(width, height) * 0.04)
    max_length = max(width, height) * 0.8
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            line_length = float(max(w, h))
            line_thickness = float(min(w, h))
            if line_length < min_length or line_length > max_length:
                continue
            if line_thickness > max(10.0, line_length * 0.18):
                continue
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue

            center_x = x + w / 2
            center_y = y + h / 2
            edge_bias = 0.0
            if center_x > width * 0.55:
                edge_bias += 0.2
            if center_y > height * 0.55:
                edge_bias += 0.2
            aspect_score = line_length / max(line_thickness, 1.0)
            score = line_length * (1.0 + edge_bias) + aspect_score
            candidates.append((score, line_length))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_by_keywords(value: Any, keywords: tuple[str, ...]) -> Any:
    for node in _iter_nodes(value):
        if isinstance(node, dict):
            text = _json_text(node, max_chars=2000).lower()
            if any(keyword.lower() in text for keyword in keywords):
                return node
        elif isinstance(node, str) and any(keyword.lower() in node.lower() for keyword in keywords):
            return node
    return None


def _value_from_path(data: Any, path: str) -> Any:
    if not path:
        return None
    current = data
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _find_scalar(value: Any, keys: tuple[str, ...]) -> Any:
    for node in _iter_nodes(value):
        if not isinstance(node, dict):
            continue
        lowered = {str(key).lower(): item for key, item in node.items()}
        for key in keys:
            if key in node and not isinstance(node[key], (dict, list)):
                return node[key]
            item = lowered.get(key.lower())
            if item is not None and not isinstance(item, (dict, list)):
                return item
    return None


def _first_number_by_keys(value: Any, keys: tuple[str, ...]) -> float | None:
    scalar = _find_scalar(value, keys)
    return _number(scalar)


def _first_number_list_by_keys(value: Any, keys: tuple[str, ...]) -> list[float]:
    for node in _iter_nodes(value):
        if not isinstance(node, dict):
            continue
        lowered = {str(key).lower(): item for key, item in node.items()}
        for key in keys:
            item = node.get(key, lowered.get(key.lower()))
            values = _number_list(item)
            if values:
                return values
    return []


def _first_string_list_by_keys(value: Any, keys: tuple[str, ...]) -> list[str]:
    for node in _iter_nodes(value):
        if not isinstance(node, dict):
            continue
        lowered = {str(key).lower(): item for key, item in node.items()}
        for key in keys:
            item = node.get(key, lowered.get(key.lower()))
            strings = _string_list(item)
            if strings:
                return strings
    return []


def _first_iso_time(value: Any) -> str:
    for node in _iter_nodes(value):
        if isinstance(node, str):
            candidate = node.strip()
        elif isinstance(node, dict):
            candidate = str(
                node.get("time") or node.get("timestamp") or node.get("recordTime") or node.get("start_time") or ""
            )
        else:
            continue
        if not candidate:
            continue
        if candidate.isdigit() and len(candidate) >= 10:
            try:
                return datetime.fromtimestamp(int(candidate[:10])).isoformat(timespec="seconds")
            except Exception:
                continue
        try:
            return datetime.fromisoformat(candidate).isoformat(timespec="seconds")
        except ValueError:
            pass
    return ""


def _default_time(index: int = 0) -> str:
    return (datetime(2026, 1, 1) + timedelta(hours=index)).isoformat(timespec="seconds")


def _date_from_text(text: str) -> str:
    match = re.search(r"(20\d{6})(\d{4})?", text)
    if not match:
        return ""
    date_part = match.group(1)
    time_part = match.group(2) or "0000"
    try:
        return datetime.strptime(date_part + time_part[:4], "%Y%m%d%H%M").isoformat(timespec="seconds")
    except ValueError:
        return ""


def _patient_id(case_brief: CaseBrief) -> str:
    for key in ("patient_id", "medicalRecordNo", "medical_record_no"):
        value = case_brief.patient_profile.get(key)
        if value not in (None, "", [], {}):
            return str(value)
    return case_brief.case_id


def _brief_text(case_brief: CaseBrief, structured: dict[str, Any] | None = None) -> str:
    return _json_text(
        {
            "patient_profile": case_brief.patient_profile,
            "chief_concern": case_brief.chief_concern,
            "key_signals": case_brief.key_signals,
            "text": (structured or {}).get("text", {}),
        },
        max_chars=3000,
    )


def _compact_for_prompt(value: Any) -> Any:
    if compact_evidence_for_prompt is None:
        return value
    try:
        return compact_evidence_for_prompt(value)
    except Exception:
        return value


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if not _is_empty(value):
            return value
    return None


def _iter_nodes(value: Any) -> list[Any]:
    nodes = [value]
    if isinstance(value, dict):
        for item in value.values():
            nodes.extend(_iter_nodes(item))
    elif isinstance(value, list):
        for item in value:
            nodes.extend(_iter_nodes(item))
    return nodes


def _json_text(value: Any, *, max_chars: int = 6000) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)[:max_chars]
    except Exception:
        return str(value)[:max_chars]


def _to_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else str(value)


def _string_list(value: Any) -> list[str]:
    if value in (None, "", [], {}):
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, list):
        values: list[str] = []
        for item in value:
            values.extend(_string_list(item))
        return values
    if isinstance(value, dict):
        values = []
        for item in value.values():
            values.extend(_string_list(item))
        return values
    return []


def _is_probable_drug_name(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < 2 or len(text) > 40:
        return False
    blocked = {"鐢ㄨ嵂", "鑽墿", "drug", "medication", "orderName"}
    if text in blocked:
        return False
    lowered = text.lower()
    if re.fullmatch(r"[a-z]\d{1,3}", lowered):
        return False
    blocked_fragments = (
        "CFU",
        "culture",
        "treatment",
        "exam",
        "test",
        "negative",
        "positive",
    )
    if any(fragment.lower() in lowered for fragment in blocked_fragments):
        return False
    drug_markers = (
        "tablet",
        "capsule",
        "injection",
        "oral",
        "mg",
        "ml",
        "iu",
    )
    return any(marker.lower() in lowered for marker in drug_markers)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _number_list(value: Any) -> list[float]:
    if isinstance(value, dict):
        values: list[float] = []
        for item in value.values():
            values.extend(_number_list(item))
        return values
    if not isinstance(value, list):
        number = _number(value)
        return [number] if number is not None else []
    values = []
    for item in value:
        number = _number(item)
        if number is not None:
            values.append(number)
    return values


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items() if not _is_empty(item)}
    if isinstance(value, list):
        return [_clean(item) for item in value if not _is_empty(item)]
    return value


def _coerce(value: Any, expected_type: str) -> Any:
    if expected_type == "string" and value is not None and not isinstance(value, (dict, list)):
        return str(value)
    if expected_type == "number":
        number = _number(value)
        return value if number is None else number
    if expected_type == "array" and isinstance(value, tuple):
        return list(value)
    return value


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str) and bool(value.strip())
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list) and len(value) > 0
    if expected_type == "object":
        return isinstance(value, dict) and len(value) > 0
    return True


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False
