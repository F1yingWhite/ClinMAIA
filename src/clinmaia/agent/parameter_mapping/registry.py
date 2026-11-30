from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapabilitySpec:
    capability_id: str
    tool_names: tuple[str, ...]
    task_names: tuple[str, ...]
    argument_fields: tuple[str, ...]

    @property
    def identifiers(self) -> tuple[str, ...]:
        return (self.capability_id, *self.tool_names, *self.task_names)


CAPABILITY_SPECS: tuple[CapabilitySpec, ...] = (
    CapabilitySpec(
        capability_id="fetal_ultrasound_classification",
        tool_names=("classify_fetal_ultrasound_image",),
        task_names=("assess_fetal_morphology_from_ultrasound",),
        argument_fields=("ultrasound_image_url",),
    ),
    CapabilitySpec(
        capability_id="fetal_region_ellipse_localization",
        tool_names=("localize_fetal_region_ellipse",),
        task_names=("fetal_segmentation",),
        argument_fields=("ultrasound_image_url", "patient_id"),
    ),
    CapabilitySpec(
        capability_id="fetal_ultrasound_plane_classification",
        tool_names=("classify_fetal_ultrasound_plane",),
        task_names=(),
        argument_fields=("ultrasound_image_url",),
    ),
    CapabilitySpec(
        capability_id="fetal_head_circumference_measurement",
        tool_names=("measure_fetal_head_circumference",),
        task_names=("measure_fetal_head_circumference_from_ultrasound",),
        argument_fields=(
            "ultrasound_image_url",
            "dicom_image_url",
            "dicom_series_urls",
            "pixel_size_mm",
            "annotation_image_url",
        ),
    ),
    CapabilitySpec(
        capability_id="cervical_image_classification",
        tool_names=("classify_cervical_image_type",),
        task_names=("assess_preterm_risk_from_cervical_morphology",),
        argument_fields=("cervical_image_url",),
    ),
    CapabilitySpec(
        capability_id="fundus_condition_classification",
        tool_names=("predict_fundus_multilabel_conditions",),
        task_names=("screen_neonatal_jaundice_and_respiratory_distress_and_provide_nursing_guidance",),
        argument_fields=("fundus_image_url",),
    ),
    CapabilitySpec(
        capability_id="food_nutrition_estimation",
        tool_names=("estimate_food_nutrition_from_image",),
        task_names=("metabolic_insulin_resistance_and_therapy_eval",),
        argument_fields=("food_image_url",),
    ),
    CapabilitySpec(
        capability_id="placenta_mri_phenotype",
        tool_names=("analyze_placenta_mri_phenotype",),
        task_names=("assess_fetal_morphology_abnormality_from_mri",),
        argument_fields=("dicom_series_urls", "mri_image_url"),
    ),
    CapabilitySpec(
        capability_id="ultrasound_report_generation",
        tool_names=("generate_ultrasound_report",),
        task_names=(),
        argument_fields=("ultrasound_montage_image_url",),
    ),
    CapabilitySpec(
        capability_id="chest_xray_classification",
        tool_names=("classify_chest_xray_image",),
        task_names=(),
        argument_fields=("chest_xray_image_url",),
    ),
    CapabilitySpec(
        capability_id="gdm_lab_evaluation",
        tool_names=("gdm_ogtt_fingerstick_eval", "task2_1_gdm_ogtt_eval"),
        task_names=(),
        argument_fields=("lab", "gestational_weeks"),
    ),
    CapabilitySpec(
        capability_id="lactation_drug_safety",
        tool_names=("lactation_drug_safety", "task5_1_lactation_drug_safety"),
        task_names=(),
        argument_fields=("drug_names",),
    ),
    CapabilitySpec(
        capability_id="lactation_risk_level",
        tool_names=("evaluate_lactation_risk_level", "task8_2_lactation_risk_level"),
        task_names=(),
        argument_fields=("drug_names",),
    ),
    CapabilitySpec(
        capability_id="genetic_wes_risk",
        tool_names=("genetic_wes_risk", "genetic_task10"),
        task_names=(),
        argument_fields=("case_id", "candidates", "phenotypes", "genome_build", "report_text"),
    ),
    CapabilitySpec(
        capability_id="genetic_nipt_risk",
        tool_names=("genetic_nipt_risk", "genetic_task11"),
        task_names=(),
        argument_fields=("event_id", "observations", "gestational_age", "fetal_fraction", "report_text"),
    ),
    CapabilitySpec(
        capability_id="genetic_cnv_risk",
        tool_names=("genetic_cnv_risk", "genetic_task12"),
        task_names=(),
        argument_fields=("case_id", "cnv_findings", "phenotypes", "genome_build", "report_text"),
    ),
    CapabilitySpec(
        capability_id="excel_lab_report_interpretation",
        tool_names=("interpret_excel_lab_report", "task25_1_interpret_excel_lab_report"),
        task_names=(),
        argument_fields=("records", "clinical_context", "patient_id"),
    ),
    CapabilitySpec(
        capability_id="hdp_risk_and_control_eval",
        tool_names=("hdp_risk_and_control_eval", "time_series_task1"),
        task_names=(),
        argument_fields=("sequence_values", "sequence"),
    ),
    CapabilitySpec(
        capability_id="glucose_time_series",
        tool_names=("time_series_task2",),
        task_names=(),
        argument_fields=("sequence",),
    ),
    CapabilitySpec(
        capability_id="fetal_growth_time_series",
        tool_names=("assess_fetal_growth_and_size_screening", "time_series_task3"),
        task_names=(),
        argument_fields=("sequence",),
    ),
    CapabilitySpec(
        capability_id="umbilical_artery_time_series",
        tool_names=("time_series_task4",),
        task_names=(),
        argument_fields=("sequence",),
    ),
    CapabilitySpec(
        capability_id="ctg_fetal_status",
        tool_names=(
            "classify_cardiotocography_and_assess_fetal_status",
            "predict_birth_score_and_asphyxia_risk_from_ctg",
            "time_series_task5",
            "time_series_task6",
            "time_series_task9",
        ),
        task_names=(),
        argument_fields=(
            "fhr_sequence",
            "toco_sequence",
            "ctg_start_time",
            "ctg_text_features",
            "image_path",
            "ctg_image_path",
        ),
    ),
    CapabilitySpec(
        capability_id="delivery_mode_prediction",
        tool_names=("predict_delivery_mode_from_cervical_dilation_trajectory", "time_series_task7"),
        task_names=(),
        argument_fields=("sequence_times", "sequence_values"),
    ),
    CapabilitySpec(
        capability_id="postpartum_bleeding",
        tool_names=(
            "postpartum_bleeding_eval",
            "assess_shock_and_transfusion_need_from_postpartum_bleeding",
            "time_series_task8",
        ),
        task_names=(),
        argument_fields=(
            "bleeding_times",
            "bleeding_values",
            "vital_times",
            "sbp_values",
            "dbp_values",
            "pulse_values",
            "respiration_values",
        ),
    ),
    CapabilitySpec(
        capability_id="asphyxia_vital_signs",
        tool_names=("assess_asphyxia_risk_from_perinatal_vital_signs", "time_series_task10"),
        task_names=(),
        argument_fields=(
            "vital_times",
            "sbp_values",
            "dbp_values",
            "pulse_values",
            "gestational_age",
            "birth_weight",
        ),
    ),
    CapabilitySpec(
        capability_id="bilirubin_time_series",
        tool_names=(
            "screen_neonatal_jaundice_and_respiratory_distress_and_provide_nursing_guidance",
            "time_series_task11",
        ),
        task_names=(),
        argument_fields=("sequence_times", "sequence_values", "bilirubin_values"),
    ),
    CapabilitySpec(
        capability_id="postnatal_growth",
        tool_names=("postnatal_growth_monitoring_and_management", "time_series_task12"),
        task_names=(),
        argument_fields=(
            "age_days",
            "weight_values",
            "length_height_values",
            "head_circumference_values",
            "sex",
            "country",
            "target_age_days",
            "delta_days",
        ),
    ),
)


_IDENTIFIER_TO_SPEC = {identifier: spec for spec in CAPABILITY_SPECS for identifier in spec.identifiers}


def resolve_capability(identifier: str) -> CapabilitySpec | None:
    return _IDENTIFIER_TO_SPEC.get(str(identifier))
