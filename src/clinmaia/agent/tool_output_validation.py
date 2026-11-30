"""Parse only the leading answer for the declared single-label task contracts."""

import copy
import re

LABELS = {
    "task17_1": {"正常分娩", "顺转剖"},
    "task4_1": {"有血栓风险", "无血栓风险"},
    "task3_1": {"有免疫感染", "无免疫感染"},
    "task2_1": {"妊娠期糖尿病", "无妊娠期糖尿病"},
    "task20_1": {"PPH发生", "PPH未发生"},
}


def validate_single_label_output(output):
    if not isinstance(output, dict) or output.get("model_task_key") not in LABELS:
        return output, None, None
    raw = str(output.get("final_output", ""))
    leading = re.split(r"\n\s*###\s*(?:Instruction|Input|Response)\s*:", raw, maxsplit=1)[0].strip().strip('“”"')
    if leading not in LABELS[output["model_task_key"]]:
        return output, {"reason": "ambiguous_or_nonconforming_leading_label"}, "tool output has no unique leading label"
    corrected = copy.deepcopy(output)
    corrected["final_output"] = leading
    corrected["predicted_label"] = leading
    audit = {
        "reason": "strict_leading_answer",
        "original_predicted_label": output.get("predicted_label"),
        "normalized_label": leading,
        "prompt_tail_removed": leading != raw.strip(),
    }
    return corrected, audit, None
