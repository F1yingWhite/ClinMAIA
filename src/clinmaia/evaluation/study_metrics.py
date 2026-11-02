"""Parse saved outputs and extract Boolean likelihoods at the same JSON prefix."""

import json
import math
import re

from clinmaia.clinical.general_obstetrics import canonical_labels


def parse_output(text, kind, task, protocol):
    if not isinstance(text, str):
        raise ValueError("Raw model output must be a JSON string")

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=object_pairs)
    if kind == "prediction":
        field = protocol["prediction_targets"][task]["field"]
        if not isinstance(value, dict) or set(value) != {field} or type(value[field]) is not bool:
            raise ValueError("Wrong prediction output contract")
        return value[field]
    catalogue = protocol["diagnosis_labels"] if kind == "diagnosis" else [t["task_name"] for t in protocol["tools"]]
    if canonical_labels(value, catalogue) != value:
        raise ValueError("Output must follow catalogue order")
    return value


def boolean_token_score(choice, task, protocol):
    """Normalize both literal label-token likelihoods at the same JSON prefix.

    This is a conditional label score, not a calibrated clinical risk. Missing
    alternatives are never assigned zero probability or inferred from hard labels.
    """
    field = protocol["prediction_targets"][task]["field"]
    method = "same_prefix_whitespace_matched_true_false_logprob_normalization_v2"
    prefix = ""
    for token in (choice.get("logprobs") or {}).get("content", []) or []:
        if re.fullmatch(r'\s*\{\s*"' + re.escape(field) + r'"\s*:\s*', prefix):
            alternatives = {v["token"]: v["logprob"] for v in token.get("top_logprobs", [])}
            match = re.fullmatch(r"(\s*)(?:true|false)", token["token"])
            positive = match[1] + "true" if match else None
            negative = match[1] + "false" if match else None
            if match and {positive, negative} <= alternatives.keys():
                a, b = alternatives[positive], alternatives[negative]
                if all(math.isfinite(x) and x <= 0 for x in (a, b)):
                    peak = max(a, b)
                    score = math.exp(a - peak) / (math.exp(a - peak) + math.exp(b - peak))
                    return {
                        "positive_score": score,
                        "score_method": method,
                        "score_evidence": {
                            "prefix": prefix,
                            "positive_token": positive,
                            "negative_token": negative,
                            "true_logprob": a,
                            "false_logprob": b,
                        },
                        "score_status": "available",
                    }
        prefix += token["token"]
    return {"positive_score": None, "score_method": method, "score_status": "missing_same_prefix_literal_candidates"}


def strict_prediction(row, protocol):
    if row["status"] != "completed" or row.get("finish_reason") != "stop":
        return None
    try:
        return parse_output(row["output"], "prediction", row["task_id"], protocol)
    except (ValueError, KeyError, TypeError):
        return None
