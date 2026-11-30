"""
项目全局配置文件

修改此文件即可控制：
1. 全局默认调用的 LLM 模型名称
2. 启用哪些工具（白名单机制）
"""

# ================== LLM 模型配置 ==================
# 可选值:
#   - "qwen2.5:72b"
#   - "qwen3:14b"
# 修改后会关联项目中所有 LLM 调用入口的默认模型
import os

LLM_MODEL_NAME = os.getenv("CLINMAIA_LLM_MODEL_NAME", "qwen3-14b-awq")
VLLM_BASE_URL = os.getenv("CLINMAIA_VLLM_BASE_URL", "http://127.0.0.1:28081/v1")
VLLM_API_KEY = os.getenv("CLINMAIA_VLLM_API_KEY", "EMPTY")
VLLM_ENABLE_THINKING = os.getenv("CLINMAIA_VLLM_ENABLE_THINKING", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


# ================== Service endpoint config ==================
# Default callback endpoint for decision support task batch results.
# Environment variable AI_DECISION_SUPPORT_CALLBACK_URL can override this value.
DECISION_SUPPORT_CALLBACK_URL = os.getenv("AI_DECISION_SUPPORT_CALLBACK_URL", "")
DECISION_SUPPORT_CALLBACK_TIMEOUT = 30


# ================== 工具白名单配置 ==================
# 只有在列表中的工具才会被 ToolRegistry 识别、注册并暴露给 LLM。
# 若需要临时禁用某个工具，直接将其从列表中注释或删除即可。
ENABLED_TOOLS = [
    "assess_asphyxia_risk_from_perinatal_vital_signs",
    "assess_early_pregnancy_risk_and_ultrasound",
    "assess_fetal_growth_and_size_screening",
    "assess_fetal_morphology_abnormality_from_mri",
    "assess_fetal_morphology_from_ultrasound",
    "assess_placental_implementation_risk_from_ultrasound",
    "assess_preterm_risk_from_cervical_morphology",
    "assess_shock_compensation_and_transfusion_necessity",
    "breastfeeding_latch_bses_eval",
    "classify_cardiotocography_and_assess_fetal_status",
    "adelivery_outcome_eval",
    "gdm_ogtt_fingerstick_eval",
    "hdp_risk_and_control_eval",
    "measure_fetal_head_circumference",
    "metabolic_insulin_resistance_and_therapy_eval",
    "postnatal_growth_monitoring_and_management",
    "postpartum_bleeding_eval",
    "predict_birth_score_and_asphyxia_risk_from_ctg",
    "predict_delivery_mode_from_cervical_dilation_trajectory",
    "predict_fetal_acidosis_and_hypoxia_tolerance_limit",
    "predict_umbilical_artery_flow_and_detect_cord_abnormality",
    "screen_neonatal_jaundice_and_respiratory_distress_and_provide_nursing_guidance",
    "serology_infection_autoimmune_eva",
    "thrombosis_caprini_eval",
]
