"""Project authoritative matrix fields; preserve model text and flag disagreements.

This checks structured consistency, not clinical entailment of narrative text.
"""

from copy import deepcopy


def apply_consensus_contract(summary, matrix):
    if matrix is None:
        return summary
    matrix = matrix.model_dump() if hasattr(matrix, "model_dump") else deepcopy(matrix)
    result = deepcopy(summary)
    consensus = []
    for item in matrix.get("consensus_items", []):
        text = item.get("recommendation") or item.get("description")
        if not text and item.get("risk_level"):
            text = f"{item.get('topic', 'risk')}: {item['risk_level']}"
        if text and text not in consensus:
            consensus.append(text)
    original = deepcopy(result.get("cross_department_consensus", []))
    mismatch = original != consensus
    result["cross_department_consensus"] = consensus
    result["consensus_matrix"] = matrix
    pending = [
        *matrix.get("conflict_items", []),
        *matrix.get("partial_conflict_items", []),
        *matrix.get("comparison_pending_items", []),
    ]
    result["unresolved_consensus_items"] = deepcopy(pending)
    result["missing_evidence"] = deepcopy(matrix.get("insufficient_evidence_items", []))
    result["system_errors"] = deepcopy(matrix.get("system_error_items", []))
    result["consistency_validation"] = {
        "matrix_id": matrix.get("matrix_id"),
        "status": "requires_review" if mismatch else "consistent",
        "model_cross_department_consensus": original,
        "corrections": ["cross_department_consensus_from_matrix"] if mismatch else [],
        "scope": "structured matrix projection; narrative clinical support not certified",
    }
    if mismatch or pending or result["missing_evidence"] or result["system_errors"]:
        result["requires_human_review"] = True
    return result
