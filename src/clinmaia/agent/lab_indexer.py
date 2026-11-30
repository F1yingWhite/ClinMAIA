from __future__ import annotations

import re
from typing import Any

MAX_INDEX_ITEMS = 60
MAX_SELECTED_REPORTS = 10
MAX_REPORT_ITEMS = 12


TOOL_LAB_KEYWORDS: dict[str, set[str]] = {
    "gdm_ogtt_fingerstick_eval": {"ogtt", "glucose", "hba1c", "insulin", "c_peptide"},
    "metabolic_insulin_resistance_and_therapy_eval": {"ogtt", "glucose", "hba1c", "insulin", "c_peptide", "lipid"},
    "hdp_risk_and_control_eval": {"urine_protein", "platelet", "liver", "renal", "uric_acid", "coagulation"},
    "thrombosis_caprini_eval": {"coagulation", "d_dimer", "platelet", "blood_count"},
    "serology_infection_autoimmune_eva": {"infection", "autoimmune", "inflammation", "blood_count"},
    "interpret_excel_lab_report": {"all"},
    "screen_neonatal_jaundice_and_respiratory_distress_and_provide_nursing_guidance": {
        "bilirubin",
        "neonatal",
        "blood_type",
        "inflammation",
        "blood_count",
        "infection",
    },
    "assess_asphyxia_risk_from_perinatal_vital_signs": {"blood_gas", "neonatal", "inflammation"},
    "postnatal_growth_monitoring_and_management": {"neonatal"},
    "postpartum_bleeding_eval": {"blood_count", "coagulation", "d_dimer"},
    "assess_shock_compensation_and_transfusion_necessity": {"blood_count", "coagulation", "d_dimer", "blood_gas"},
    "interpret_nipt_cma_report": {"genetic", "screening"},
}


KEYWORD_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("ogtt", ("ogtt", "服糖", "糖耐量", "葡萄糖测定(ogtt", "葡萄糖测定（ogtt")),
    ("glucose", ("葡萄糖", "血糖", "glucose", "glu")),
    ("hba1c", ("糖化血红蛋白", "hba1c")),
    ("insulin", ("胰岛素", "insulin")),
    ("c_peptide", ("c肽", "c-peptide")),
    ("lipid", ("血脂", "胆固醇", "甘油三酯", "hdl", "ldl")),
    ("urine_protein", ("尿蛋白", "尿常规", "蛋白", "尿微量白蛋白")),
    ("platelet", ("血小板", "plt", "platelet")),
    ("liver", ("肝功能", "谷丙", "谷草", "alt", "ast", "胆汁酸", "总胆汁酸")),
    ("renal", ("肾功能", "肌酐", "尿素", "creatinine", "cr", "bun")),
    ("uric_acid", ("尿酸", "uric")),
    ("coagulation", ("凝血", "pt", "aptt", "fib", "纤维蛋白原", "凝血酶")),
    ("d_dimer", ("d-二聚体", "d二聚体", "d-dimer", "d_dimer")),
    ("blood_count", ("血常规", "白细胞", "红细胞", "血红蛋白", "hemoglobin", "wbc", "rbc", "hb")),
    ("infection", ("乙肝", "hiv", "梅毒", "torch", "巨细胞", "风疹", "单纯疱疹", "支原体", "衣原体", "培养", "gbs")),
    ("autoimmune", ("自身抗体", "抗核", "免疫", "抗磷脂", "ana", "抗体", "thyroid", "tsh", "ft3", "ft4")),
    ("inflammation", ("crp", "c反应蛋白", "pct", "降钙素原", "炎症")),
    ("bilirubin", ("胆红素", "bilirubin", "tbil", "dbil", "ibil")),
    ("blood_type", ("血型", "abo", "rh", "coombs")),
    ("blood_gas", ("血气", "ph", "乳酸", "氧分压", "二氧化碳")),
    ("genetic", ("nipt", "cma", "wes", "核型", "染色体", "基因")),
    ("screening", ("唐筛", "筛查", "afp", "hcg", "progesterone", "estradiol", "孕酮", "雌二醇", "ue3")),
    ("neonatal", ("新生儿", "儿", "脐血", "combas")),
]


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        return " ".join(_as_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_as_text(item) for item in value)
    return ""


def _extract_date(source_key: str, record: Any) -> str:
    if isinstance(record, dict):
        for key in ("reportDt", "reportDate", "report_time", "reportTime", "sample_time"):
            if record.get(key):
                return str(record[key])
    match = re.search(r"(20\d{6,10})", source_key)
    return match.group(1) if match else ""


def _iter_items(record: Any) -> list[dict[str, Any]]:
    if isinstance(record, list):
        return [item for item in record if isinstance(item, dict)]
    if isinstance(record, dict):
        for key in ("items", "records", "details", "resultList", "testItems"):
            value = record.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [record]
    return []


def _item_name(item: dict[str, Any]) -> str:
    for key in ("testItemName", "item_name", "itemName", "name", "projectName", "testName"):
        if item.get(key):
            return str(item[key])
    return ""


def _abnormal_flag(item: dict[str, Any]) -> str:
    for key in ("abnormalFlag", "abnormal_flag", "flag", "resultFlag"):
        if item.get(key):
            return str(item[key])
    return ""


def _classify_keywords(text: str) -> list[str]:
    lowered = text.lower()
    tags = []
    for tag, needles in KEYWORD_RULES:
        if any(needle.lower() in lowered for needle in needles):
            tags.append(tag)
    return sorted(set(tags))


def _build_one_index(source_key: str, record: Any, section: str) -> dict[str, Any]:
    items = _iter_items(record)
    item_names = [_item_name(item) for item in items if _item_name(item)]
    abnormal_items = [
        {
            "item_name": _item_name(item),
            "result": item.get("testResult") or item.get("result") or item.get("value"),
            "flag": _abnormal_flag(item),
            "reference_range": item.get("referenceRange") or item.get("reference_range"),
        }
        for item in items
        if _abnormal_flag(item) and _abnormal_flag(item).upper() not in {"N", "NORMAL", "阴性", "-"}
    ]
    text = " ".join([source_key, section, _as_text(item_names), _as_text(abnormal_items)])
    keywords = _classify_keywords(text)
    if "newborn" in section or "新生儿" in text:
        keywords.append("neonatal")
    return {
        "source_key": source_key,
        "section": section,
        "report_date": _extract_date(source_key, record),
        "item_names": item_names[:30],
        "abnormal_count": len(abnormal_items),
        "abnormal_preview": abnormal_items[:8],
        "keywords": sorted(set(keywords)),
        "item_count": len(items),
    }


def build_lab_index(sections: dict[str, Any]) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    index: list[dict[str, Any]] = []

    for section, payload in sections.items():
        if _is_empty(payload):
            continue
        if isinstance(payload, dict):
            for source_key, record in payload.items():
                qualified_key = f"{section}:{source_key}"
                raw[qualified_key] = record
                index.append(_build_one_index(qualified_key, record, section))
        elif isinstance(payload, list):
            for idx, record in enumerate(payload):
                source_key = f"{section}:{idx}"
                raw[source_key] = record
                index.append(_build_one_index(source_key, record, section))
        else:
            raw[section] = payload
            index.append(_build_one_index(section, payload, section))

    index.sort(key=lambda item: (item.get("abnormal_count", 0), item.get("report_date", "")), reverse=True)
    return {
        "raw": raw,
        "index": index,
        "index_prompt": index[:MAX_INDEX_ITEMS],
        "total_reports": len(index),
    }


def retrieve_lab_for_tools(
    lab_payload: dict[str, Any],
    tool_names: list[str],
    *,
    extra_keywords: set[str] | None = None,
) -> dict[str, Any]:
    raw = lab_payload.get("raw") if isinstance(lab_payload, dict) else {}
    index = lab_payload.get("index") if isinstance(lab_payload, dict) else []
    if not isinstance(raw, dict) or not isinstance(index, list):
        return {}

    wanted: set[str] = set()
    for tool_name in tool_names:
        wanted.update(TOOL_LAB_KEYWORDS.get(tool_name, set()))
    wanted.update(extra_keywords or set())

    selected_index: list[dict[str, Any]] = []
    if "all" in wanted:
        selected_index = index[:MAX_SELECTED_REPORTS]
    else:
        for item in index:
            keywords = set(item.get("keywords") or [])
            if keywords & wanted:
                selected_index.append(item)
            if len(selected_index) >= MAX_SELECTED_REPORTS:
                break

    selected_records = {}
    for item in selected_index:
        source_key = item.get("source_key")
        if not source_key or source_key not in raw:
            continue
        record = raw[source_key]
        if isinstance(record, list):
            selected_records[source_key] = record[:MAX_REPORT_ITEMS]
        else:
            selected_records[source_key] = record

    return {
        "selected_index": selected_index,
        "selected_records": selected_records,
        "requested_keywords": sorted(wanted),
        "total_reports": lab_payload.get("total_reports", len(index)),
    }
