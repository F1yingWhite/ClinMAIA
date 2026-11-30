from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT_UNIFIED_INFERENCE_URL = (os.environ.get("UNIFIED_INFERENCE_SERVICE_URL") or "http://127.0.0.1:8020").rstrip("/")


@dataclass(frozen=True)
class ToolSpec:
    task_name: str
    modality: str
    aliases: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class AgentConfig:
    agent_id: str
    department_name: str
    description: str
    responsibility: str
    tools: tuple[ToolSpec, ...]


AGENT_CONFIGS: tuple[AgentConfig, ...] = (
    AgentConfig(
        agent_id="maternal_medicine",
        department_name="Maternal Medicine Agent",
        description="Maternal medical complications, metabolism, blood pressure, infection/immunity, thrombosis, and medication-risk management.",
        responsibility="Own maternal disease recognition, risk stratification, treatment response, and maternal internal-medicine follow-up.",
        tools=(
            ToolSpec(
                "estimate_food_nutrition_from_image", "cv", ("food_nutrition",), "Estimate nutrition from a food image."
            ),
            ToolSpec(
                "task2_1_gdm_ogtt_eval",
                "text",
                ("task2_1", "text_task2", "gdm_ogtt", "gdm_ogtt_eval"),
                "Evaluate GDM and OGTT records.",
            ),
            ToolSpec(
                "time_series_task2",
                "time_series",
                (),
                "Forecast glucose and insulin-start label from glucose/OGTT/HbA1c series.",
            ),
            ToolSpec(
                "time_series_task1",
                "time_series",
                (),
                "Forecast 24-hour blood pressure after first antihypertensive medication.",
            ),
            ToolSpec(
                "task25_1_interpret_excel_lab_report",
                "text",
                ("task25_1", "interpret_excel_lab_report", "interpret_lab_exam_records"),
                "Interpret structured lab and exam records.",
            ),
            ToolSpec(
                "task3_1_immune_infection_label",
                "text",
                ("task3_1", "task3_text", "immune_infection"),
                "Infer immune or infection labels.",
            ),
            ToolSpec(
                "task4_1_maternal_thrombosis_risk",
                "text",
                ("task4_1", "task4_text", "maternal_thrombosis"),
                "Assess maternal thrombosis risk.",
            ),
            ToolSpec(
                "predict_fundus_multilabel_conditions",
                "cv",
                ("fundus_conditions",),
                "Predict fundus-related maternal vascular labels.",
            ),
        ),
    ),
    AgentConfig(
        agent_id="fetal_medicine",
        department_name="Fetal Medicine Agent",
        description="Fetal imaging, structural abnormality, genetics, placenta, umbilical cord, fetal growth, and antenatal fetal surveillance.",
        responsibility="Own fetal and placental diagnosis before delivery and collaborate with maternal medicine and general obstetrics when systemic risk is present.",
        tools=(
            ToolSpec(
                "classify_fetal_ultrasound_image", "cv", ("fetal_ultrasound",), "Classify fetal ultrasound abnormality."
            ),
            ToolSpec(
                "localize_fetal_region_ellipse",
                "cv",
                ("fetal_ellipse", "fetal_segmentation"),
                "Localize the main fetal region as a fitted ellipse in an ultrasound image.",
            ),
            ToolSpec("classify_fetal_ultrasound_plane", "cv", ("fetal_plane",), "Classify fetal ultrasound plane."),
            ToolSpec(
                "measure_fetal_head_circumference",
                "cv",
                ("head_circumference",),
                "Measure fetal head circumference from ultrasound.",
            ),
            ToolSpec("analyze_placenta_mri_phenotype", "cv", ("placenta_mri",), "Analyze placenta MRI phenotype."),
            ToolSpec(
                "generate_ultrasound_report",
                "cv",
                ("ultrasound_report",),
                "Generate an ultrasound report from an ultrasound montage image.",
            ),
            ToolSpec(
                "amniotic_fluid_volume", "cv", (), "Classify amniotic fluid volume from an ultrasound montage image."
            ),
            ToolSpec(
                "umbilical_cord_abnormality",
                "cv",
                (),
                "Detect umbilical cord abnormalities from an ultrasound montage image.",
            ),
            ToolSpec("time_series_task3", "time_series", (), "Forecast fetal growth follow-up measurements."),
            ToolSpec("time_series_task4", "time_series", (), "Forecast umbilical artery S/D and PI follow-up values."),
            ToolSpec(
                "genetic_wes_risk",
                "genetics",
                ("genetic_task10",),
                "Interpret WES or VCF candidate variants and fetal single-gene disease risk.",
            ),
            ToolSpec(
                "genetic_nipt_risk",
                "genetics",
                ("genetic_task11",),
                "Interpret NIPT or NIPT-PLUS chromosome screening risk.",
            ),
            ToolSpec("genetic_cnv_risk", "genetics", ("genetic_task12",), "Interpret CMA or CNV copy-number findings."),
        ),
    ),
    AgentConfig(
        agent_id="general_obstetrics",
        department_name="General Obstetrics Agent",
        description="Routine and high-risk labor management, cervical assessment, CTG, delivery planning, obstetric emergencies, and peripartum hemorrhage.",
        responsibility="Own labor-course, delivery-mode, cervical, CTG, acidosis, and obstetric emergency decisions.",
        tools=(
            ToolSpec(
                "delivery_outcome",
                "text",
                ("task17_1_delivery_outcome_classification", "task17_1", "task17"),
                "Classify delivery outcome from admission and obstetric features.",
            ),
            ToolSpec("classify_cervical_image_type", "cv", ("cervical_type",), "Classify cervical image type."),
            ToolSpec("time_series_task5", "time_series", (), "Classify CTG grade from CTG image or FHR/TOCO series."),
            ToolSpec("time_series_task6", "time_series", (), "Predict fetal acidosis pH from CTG evidence."),
            ToolSpec(
                "time_series_task7", "time_series", (), "Predict delivery mode from cervical dilation trajectory."
            ),
            ToolSpec(
                "task20_1_pph_classification",
                "text",
                ("task20_1", "text_task20", "pph_classification"),
                "Classify postpartum hemorrhage risk.",
            ),
            ToolSpec(
                "time_series_task8",
                "time_series",
                (),
                "Forecast next bleeding amount from labor and vital-sign series.",
            ),
            ToolSpec(
                "postpartum_hemorrhage_risk",
                "cv",
                (),
                "Predict major hemorrhage risk from a pre-delivery ultrasound montage image.",
            ),
        ),
    ),
    AgentConfig(
        agent_id="neonatology",
        department_name="Neonatology Agent",
        description="Neonatal transition, resuscitation, Apgar/asphyxia, jaundice, respiratory status, feeding, lactation, and early newborn outcomes.",
        responsibility="Own neonatal outcome preparation and early postnatal assessment, including feeding and lactation-related newborn management.",
        tools=(
            ToolSpec("time_series_task9", "time_series", (), "Predict 1-minute Apgar from CTG evidence."),
            ToolSpec(
                "time_series_task10",
                "time_series",
                (),
                "Predict neonatal asphyxia risk from perinatal maternal vital signs.",
            ),
            ToolSpec("time_series_task11", "time_series", (), "Forecast next neonatal bilirubin value."),
            ToolSpec("time_series_task12", "time_series", (), "Forecast child growth measurements."),
            ToolSpec(
                "task8_1_neonatal_feeding_labels",
                "text",
                ("task8_1", "task8", "neonatal_feeding"),
                "Infer neonatal feeding labels.",
            ),
            ToolSpec(
                "task8_1_lactation_labels",
                "text",
                ("task8_1_lactation", "task8_lactation", "lactation_labels"),
                "Infer lactation-management labels.",
            ),
            ToolSpec(
                "task8_1_preterm_gut_labels",
                "text",
                ("task8_1_preterm_gut", "task8_preterm_gut", "preterm_gut_labels"),
                "Infer preterm feeding and gut-ecology labels.",
            ),
            ToolSpec(
                "classify_chest_xray_image", "cv", ("chest_xray",), "Classify neonatal chest X-ray image findings."
            ),
            ToolSpec(
                "task5_1_lactation_drug_safety",
                "text",
                ("task5_1", "lactation_drug_safety", "lactmed_drug_safety"),
                "Generate lactation medication safety advice.",
            ),
            ToolSpec(
                "task8_2_lactation_risk_level",
                "text",
                ("task8_2", "lactation_risk_level", "lactmed_risk_level"),
                "Evaluate lactation medication risk level.",
            ),
        ),
    ),
)

# Prediction adapters are task tools, never the general department speaker.
_prediction_specs = json.loads((Path(__file__).resolve().parent / "config/prediction_tools.json").read_text(encoding="utf-8"))["tasks"]
AGENT_CONFIGS = tuple(
    replace(
        agent,
        tools=agent.tools
        + tuple(
            ToolSpec(
                spec["tool_name"],
                "multimodal_prediction",
                (spec["task_id"],),
                spec["task_id"]
                + " "
                + spec["name"]
                + "。需提供prediction_inputs."
                + spec["task_id"]
                + "的原生任务快照；调用对应LoRA预测，仅在需要该任务预测时选择。",
            )
            for spec in _prediction_specs
            if spec["specialty_id"] == agent.agent_id
        ),
    )
    for agent in AGENT_CONFIGS
)
MAX_MDT_AGENTS = len(AGENT_CONFIGS)


AGENT_ID_ALIASES: dict[str, str] = {
    "pregnancy_management": "maternal_medicine",
    "maternal_fetal_high_risk": "maternal_medicine",
    "prenatal_imaging_genetics": "fetal_medicine",
    "intrapartum_emergency": "general_obstetrics",
    "postpartum_neonatal": "neonatology",
}


def normalize_agent_id(agent_id: str) -> str:
    return AGENT_ID_ALIASES.get(agent_id, agent_id)


PHASE_AGENT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "pregnancy": (
        "maternal_medicine",
        "fetal_medicine",
        "general_obstetrics",
    ),
    "intrapartum": ("general_obstetrics", "fetal_medicine", "neonatology"),
    "postpartum": ("neonatology", "general_obstetrics", "maternal_medicine"),
    "neonatal": ("neonatology", "general_obstetrics"),
}

AGENT_PHASE_COVERAGE: dict[str, set[str]] = {
    "maternal_medicine": {"pregnancy", "postpartum"},
    "fetal_medicine": {"pregnancy", "intrapartum"},
    "general_obstetrics": {"pregnancy", "intrapartum", "postpartum"},
    "neonatology": {"intrapartum", "postpartum", "neonatal"},
}

DEFAULT_AGENT_BY_PHASE: dict[str, str] = {
    "pregnancy": "maternal_medicine",
    "intrapartum": "general_obstetrics",
    "postpartum": "neonatology",
    "neonatal": "neonatology",
}


def candidate_agents_for_phases(detected_phases: list[str]) -> set[str]:
    configured_agent_ids = {config.agent_id for config in AGENT_CONFIGS}
    phases = [phase for phase in detected_phases if phase in PHASE_AGENT_CANDIDATES]
    if not phases:
        return configured_agent_ids
    return {
        normalize_agent_id(agent_id)
        for phase in phases
        for agent_id in PHASE_AGENT_CANDIDATES[phase]
        if normalize_agent_id(agent_id) in configured_agent_ids
    }
