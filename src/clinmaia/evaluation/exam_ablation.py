"""Source-description examination mapping and auditable fixed-test deletions."""

import copy
import re
from collections import Counter

from clinmaia.data.clinical_records import pack_records, unpack_records

GROUPS = {
    "cbc": "Complete blood count",
    "urinalysis": "Urinalysis",
    "glucose": "Glucose biochemistry",
    "inflammation": "Inflammatory markers",
    "ultrasound": "Routine ultrasound",
    "mri": "MRI",
    "doppler": "Doppler ultrasound",
    "ctg": "Cardiotocography",
    "labor": "Labour-related findings",
    "coagulation": "Coagulation",
    "vitals": "Maternal vital signs",
    "fetal_heart_spot": "Spot fetal heart rate",
    "anthropometry": "Current anthropometry",
    "liver": "Liver function",
    "renal": "Renal function",
    "platelet_function": "Platelet function",
    "urine_protein": "Quantitative urine protein",
    "obstetric_exam": "Obstetric examination",
}
US_CODES = {
    "AC",
    "AFI",
    "BPD",
    "FL",
    "HC",
    "HL",
    "CERVICAL_LENGTH",
    "EFW",
    "FETAL_PRESENTATION",
    "AMNIOTIC_FLUID_DEPTH",
    "MVP",
}
SCALARS = {
    "bishop_assessments": {"labor"},
    "cervical_consistency": {"labor"},
    "cervical_dilation": {"labor"},
    "cervical_position": {"labor"},
    "fetal_station": {"labor"},
    "fetal_position_codes": {"ultrasound", "obstetric_exam"},
    "fetal_presentations": {"ultrasound", "obstetric_exam"},
    "bmi": {"anthropometry"},
    "height": {"anthropometry"},
    "weight": {"anthropometry"},
    "height_cm": {"anthropometry"},
    "weight_kg": {"anthropometry"},
    "pregnancy_weight_kg": {"anthropometry"},
    "admission_bmi": {"anthropometry"},
    "admission_weight_kg": {"anthropometry"},
    "maternal_height_cm": {"anthropometry"},
}


def packed(value):
    return isinstance(value, dict) and (
        "column_groups" in value or "record_groups" in value or ("columns" in value and "rows" in value)
    )


def groups(value):
    """Classify an atomic measurement/report, not arbitrary clinical prose."""
    if not isinstance(value, dict):
        return set()
    name = str(value.get("item_name", value.get("item", "")))
    code = str(value.get("item_code", ""))
    if any(k in value for k in ("findings", "impression", "conclusion")):
        modality = str(value.get("modality", "")) + " " + str(value.get("exam_name", ""))
        if re.search(r"MRI|MR\b|磁共振", modality, re.I):
            return {"mri"}
        if re.search(r"ultrasound|\bUS\b|超声|彩超", modality, re.I):
            text = " ".join(str(value.get(k, "")) for k in ("findings", "impression", "conclusion", "measurements"))
            return (
                {"ultrasound", "doppler"}
                if re.search(r"血流|多普勒|阻力指数|搏动指数|S[/／]D|流速", text, re.I)
                else {"ultrasound"}
            )
        return {"unresolved_report"}
    if not any(k in value for k in ("item_name", "item", "item_code")):
        return set()
    if code in US_CODES:
        return {"ultrasound"}
    if re.fullmatch(r"(?:MCA|UA|UTA|DV)_(?:PI|RI|SD|PSV)", code) or code in {"SD", "PI"}:
        return {"doppler"}
    if code == "FHR" or name == "胎心率":
        return {"fetal_heart_spot"}
    if code in {"TEMP", "HR"} or name in {"体温", "脉搏", "血压"}:
        return {"vitals"}
    if name in {
        "cervical_consistency",
        "cervical_dilation",
        "cervical_position",
        "fetal_station",
        "contractions",
        "membrane_or_amniotic_status",
    }:
        return {"labor"}
    if name == "pelvic_measurement":
        return {"obstetric_exam"}
    if name in {"oxytocin", "analgesia_or_pain"}:
        return set()  # Fixed medication/symptom background.
    if "镜检" in name or "白细胞酯酶" in name:
        return {"unresolved_specimen"}
    if "24小时尿蛋白" in name:
        return {"urine_protein"}
    if re.search(r"糖化|HbA1c|葡萄糖|OGTT|血糖", name, re.I):
        return {"glucose"}
    if re.search(r"反应蛋白|反應蛋白|降钙素原|CRP|PCT", name, re.I):
        return {"inflammation"}
    if re.search(r"聚集", name):
        return {"platelet_function"}
    if re.search(r"纤维蛋白原|二聚体|凝血|APTT|INR|^PT$", name, re.I):
        return {"coagulation"}
    if re.search(r"白细胞|红细胞|血红蛋白|血小板|HGB|HCT|PLT|WBC", name, re.I) or code == "HGB":
        return {"cbc"}
    if name in {"白蛋白", "谷草转氨酶", "谷丙转氨酶"}:
        return {"liver"}
    if name in {"尿酸", "肌酐"}:
        return {"renal"}
    return {"unresolved_measurement"}


MISSING = object()

# Only current admission conclusions with explicit examination content are
# redacted. Historical conditions and nonspecific diagnoses have no invented
# provenance. Matched spans, rather than entire mixed diagnosis strings, go.
DIAGNOSIS_SPANS = [
    (r"妊娠期(?:发生的)?糖尿病(?:A[12]型)?", {"glucose"}),
    (r"(?<!地中海)(?:妊娠合并)?(?:轻度|中度|重度)?贫血", {"cbc"}),
    (r"[LR](?:O[APT]|S[A-P]|ScA)|臀先露|肩先露", {"ultrasound", "obstetric_exam"}),
    (r"(?:妊娠合并)?羊水过多|脐带绕颈(?:[一二三四\d]+周)?|单脐动脉|妊娠合并巨大儿[？?]?", {"ultrasound"}),
    (r"胎心监护异常", {"ctg"}),
    (r"(?:先兆)?临产|先兆早产|胎膜早破", {"labor"}),
    (r"白大衣高血压|妊娠期高血压[?？]?|妊娠合并窦性心动过速", {"vitals"}),
    (r"(?:妊娠合并)?肥胖症", {"anthropometry"}),
]


def diagnosis_groups(text):
    return set().union(*(g for pattern, g in DIAGNOSIS_SPANS if re.search(pattern, text)))


def redact_diagnosis(text, target, path, removed):
    result = text
    for pattern, assigned in DIAGNOSIS_SPANS:
        if target not in assigned:
            continue
        for match in re.finditer(pattern, result):
            # Hereditary thalassemia is background, not current CBC evidence.
            if target == "cbc" and result[max(0, match.start() - 4) : match.start()].endswith("地中海"):
                continue
            removed.append(
                {"path": list(path), "groups": sorted(assigned), "kind": "diagnosis_span", "value": match.group()}
            )
        result = re.sub(r"(?<!地中海)" + pattern, "", result) if target == "cbc" else re.sub(pattern, "", result)
    return result.strip(" ,，")


def transform(value, target, path=(), removed=None):
    removed = [] if removed is None else removed
    if packed(value):
        records = unpack_records(value)
        kept = transform(records, target, (*path, "@unpacked"), removed)
        if kept == records:
            return copy.deepcopy(value)
        if kept is MISSING:
            return MISSING
        result = pack_records(kept)
        assert unpack_records(result) == kept
        return result
    if isinstance(value, list):
        kept = []
        for i, child in enumerate(value):
            item = transform(child, target, (*path, i), removed)
            if item is not MISSING:
                kept.append(item)
        return kept if kept or not value else MISSING
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    assigned = groups(value)
    if target in assigned:
        removed.append({"path": list(path), "groups": sorted(assigned), "value": value, "kind": "atomic_exam"})
        return MISSING
    result = {}
    before = len(removed)
    for key, child in value.items():
        if key == "admission_diagnoses":
            texts = [redact_diagnosis(x, target, (*path, key, i), removed) for i, x in enumerate(child)]
            if any(texts):
                result[key] = [x for x in texts if x]
            continue
        if key in SCALARS and target in SCALARS[key] and child is not None:
            removed.append(
                {"path": [*path, key], "groups": sorted(SCALARS[key]), "value": child, "kind": "structured_copy"}
            )
            continue
        item = transform(child, target, (*path, key), removed)
        if item is not MISSING:
            result[key] = item
    if len(removed) != before:
        for key in ("summary", "keywords", "latest_available_gestational_week_bin"):
            if key in result:
                removed.append(
                    {
                        "path": [*path, key],
                        "groups": [target],
                        "value": result.pop(key),
                        "kind": "derived_annotation",
                    }
                )
        if "imaging_reports" not in result and "reports" not in result:
            for key in ("available_modalities", "preoperative_placenta_assessment"):
                if key in result:
                    removed.append(
                        {
                            "path": [*path, key],
                            "groups": [target],
                            "value": result.pop(key),
                            "kind": "report_annotation",
                        }
                    )
        if "content" in value and "content" not in result:
            return MISSING
    return result if result or not value else MISSING


def coverage(value):
    count = Counter()
    if packed(value):
        return coverage(unpack_records(value))
    if isinstance(value, dict):
        count.update(groups(value))
        for key, child in value.items():
            if key == "admission_diagnoses":
                for text in child:
                    count.update(diagnosis_groups(text))
            if key in SCALARS and child is not None:
                count.update(SCALARS[key])
            count.update(coverage(child))
    elif isinstance(value, list):
        for child in value:
            count.update(coverage(child))
    return count
