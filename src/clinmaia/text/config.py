from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BINARY_LABELS = {
    "task2_1": ("Gestational diabetes mellitus", "No gestational diabetes mellitus"),
    "task3_1": ("Immune or infectious disease", "No immune or infectious disease"),
    "task4_1": ("Critical illness or thrombosis risk", "No critical illness or thrombosis risk"),
    "task17_1": ("Conversion to caesarean delivery", "Normal delivery"),
    "task20_1": ("Postpartum haemorrhage", "No postpartum haemorrhage"),
}

SOURCE_LABEL_ALIASES = {
    "妊娠期糖尿病": "Gestational diabetes mellitus",
    "无妊娠期糖尿病": "No gestational diabetes mellitus",
    "免疫感染": "Immune or infectious disease",
    "无免疫感染": "No immune or infectious disease",
    "有危重症或血栓风险": "Critical illness or thrombosis risk",
    "无危重症或血栓风险": "No critical illness or thrombosis risk",
    "顺转剖": "Conversion to caesarean delivery",
    "正常分娩": "Normal delivery",
    "PPH发生": "Postpartum haemorrhage",
    "PPH未发生": "No postpartum haemorrhage",
    "低血糖": "Hypoglycaemia",
    "无低血糖": "No hypoglycaemia",
    "黄疸": "Jaundice",
    "无黄疸": "No jaundice",
    "新生儿喂养问题": "Neonatal feeding problem",
    "无新生儿喂养问题": "No neonatal feeding problem",
    "早产儿": "Preterm infant",
    "无早产儿": "No preterm infant",
    "非早产儿": "No preterm infant",
    "低出生体重儿": "Low-birthweight infant",
    "无低出生体重儿": "No low-birthweight infant",
    "非低出生体重儿": "No low-birthweight infant",
    "喂养不耐受": "Feeding intolerance",
    "无喂养不耐受": "No feeding intolerance",
    "坏死性小肠结肠炎": "Necrotising enterocolitis",
    "无坏死性小肠结肠炎": "No necrotising enterocolitis",
    "泌乳管理": "lactation_management",
    "早产儿喂养": "preterm_feeding",
    "肠道微生态": "gut_microbiota",
}

PROMPT_VERSION = "clinmaia-text-en-v2.0.0"

TASK_INSTRUCTIONS = {
    **{
        task: "This is a binary classification task. Return exactly one label: "
        + " or ".join(labels)
        + ". Return only the label itself, without analysis, explanation, evidence, Markdown or JSON."
        for task, labels in BINARY_LABELS.items()
    },
    "task8_lactation": (
        "Perform multilabel classification. Choose exactly one label from each pair: "
        "Hypoglycaemia/No hypoglycaemia; Jaundice/No jaundice; "
        "Neonatal feeding problem/No neonatal feeding problem. "
        'Return only JSON with the key "lactation_management" and an array of the three selected labels in that order. '
        "Do not invent labels or return input fields, gestational age, weight, risk factors or explanations."
    ),
    "task8_preterm_gut": (
        "Perform multilabel classification. Choose exactly one label from each pair: "
        "Preterm infant/No preterm infant; Low-birthweight infant/No low-birthweight infant; "
        "Feeding intolerance/No feeding intolerance; Necrotising enterocolitis/No necrotising enterocolitis. "
        'Return only JSON with "preterm_feeding" containing the first three selected labels in order '
        'and "gut_microbiota" containing the fourth selected label. '
        "Do not invent labels or return input fields, gestational age, weight, risk factors or explanations."
    ),
}


def resolve_text_task(sample):
    """Resolve task declarations, falling back to instruction text."""
    metadata = sample.get("metadata") or {}
    declared = {
        value
        for source in (sample, metadata)
        for key in ("task", "task_key", "task_id")
        if isinstance((value := source.get(key)), str) and value in TASK_INSTRUCTIONS
    }
    if len(declared) == 1:
        return next(iter(declared))
    if len(declared) > 1:
        raise ValueError("Conflicting text task declarations")
    instruction = str(sample.get("instruction", "")).strip()
    exact = [task for task, text in TASK_INSTRUCTIONS.items() if instruction == text]
    if exact:
        return exact[0]
    instruction = instruction.casefold()
    markers = {
        "task2_1": ("妊娠期糖尿病", "gestational diabetes", "gdm"),
        "task3_1": ("免疫感染", "免疫或感染", "immune or infectious"),
        "task4_1": ("危重症", "血栓风险", "critical illness", "thrombosis risk"),
        "task8_lactation": ("泌乳管理", "新生儿喂养问题", "lactation", "neonatal feeding problem"),
        "task8_preterm_gut": ("早产儿喂养", "肠道微生态", "preterm feeding", "gut microbiota", "gut_microbiota"),
        "task17_1": ("顺转剖", "正常分娩", "试产", "conversion to caesarean", "normal delivery", "trial of labour"),
        "task20_1": ("产后出血", "pph", "postpartum haemorrhage"),
    }
    candidates = {task for task, terms in markers.items() if any(term in instruction for term in terms)}
    if len(candidates) != 1:
        raise ValueError("English text prompts require one known task declared by routing or instruction")
    return next(iter(candidates))


def english_source_labels(value):
    """Translate label aliases recursively."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            translated_key = SOURCE_LABEL_ALIASES.get(key, key)
            if translated_key in result:
                raise ValueError(f"Duplicate field after label translation: {translated_key}")
            result[translated_key] = english_source_labels(item)
        return result
    if isinstance(value, list):
        return [english_source_labels(item) for item in value]
    return SOURCE_LABEL_ALIASES.get(value, value) if isinstance(value, str) else value
