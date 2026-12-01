"""Source binding, annotation and reviewed-exclusion checks for protocol data."""

import json
from datetime import datetime
from pathlib import Path

from clinmaia.clinical.general_obstetrics import (
    PREDICTIONS,
    PROFILE,
    canonical_labels,
    clinical_payload,
    parse_user,
    read_jsonl,
)
from clinmaia.config import find_repository_root


def _default_root() -> Path:
    try:
        return find_repository_root(Path(__file__))
    except FileNotFoundError:
        return Path.cwd()


ROOT = _default_root()


def project_path(value, root: Path | str | None = None):
    """Resolve build inputs relative to root (checkout or cwd), preserving absolute paths."""
    path = Path(value)
    if path.is_absolute():
        return path
    base = Path(root) if root is not None else _default_root()
    return base / path


def unique_index(path, fields):
    """Index actual JSONL rows by their complete identity; reject duplicates."""
    result = {}
    for row in read_jsonl(path):
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate identity in {path.name}")
        result[key] = row
    return result


def reviewed_annotation(annotation, binding, payload, task_type, protocol):
    """Require an exhaustive, time-qualified human review of this exact input."""
    for field in (
        "source_sample_id",
        "patient",
        "source_episode_ref",
        "split",
        "protocol_version",
        "source_file",
        "source_row",
    ):
        if annotation.get(field) != binding[field] or not binding[field]:
            raise ValueError(f"Annotation lacks exact {field} binding")
    reviewer = annotation.get("reviewed_by")
    if annotation.get("label_status") != "human_verified" or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Annotation requires a named human review")
    if type(annotation.get("source_row")) is not int:
        raise ValueError("Annotation source_row must be an integer row number")
    if annotation.get("complete_catalog_review") is not True or annotation.get("current_evidence_only") is not True:
        raise ValueError("Annotation must review all candidates against the current visible input")
    catalogue = (
        protocol["diagnosis_labels"] if task_type == "diagnosis" else [t["task_name"] for t in protocol["tools"]]
    )
    labels = canonical_labels(annotation.get("labels"), catalogue)
    source_support = annotation.get("evidence_by_label")
    if not isinstance(source_support, dict):
        raise ValueError("Each selected label requires visible evidence references")
    support = {}
    for source_label, refs in source_support.items():
        label = canonical_labels([source_label], catalogue)[0]
        if label in support:
            raise ValueError("Annotation evidence labels collide after source-alias mapping")
        support[label] = refs
    if set(support) != set(labels):
        raise ValueError("Each selected label requires visible evidence references")
    evidence_ids = {item["evidence_id"] for item in payload["evidence_items"]}
    for refs in support.values():
        if not isinstance(refs, list) or not refs or not all(isinstance(ref, str) for ref in refs):
            raise ValueError("Malformed annotation evidence references")
        if not set(refs) <= evidence_ids:
            raise ValueError("Annotation refers to unavailable clinical evidence")
    empty_reason = annotation.get("empty_reason")
    if not labels and (not isinstance(empty_reason, str) or not empty_reason.strip()):
        raise ValueError("An empty label set requires a reviewed reason, not missing annotation")
    if task_type == "diagnosis" and annotation.get("target") != "current_diagnosis":
        raise ValueError("Discharge/future diagnoses cannot supervise current diagnosis")
    if task_type == "tool_selection":
        if annotation.get("target") != "necessary_tools_now":
            raise ValueError("Wrong tool-selection target")
        for flag in (
            "clinical_necessity_reviewed",
            "available_inputs_reviewed",
            "existing_results_reviewed",
            "conditional_future_results_excluded",
        ):
            if annotation.get(flag) is not True:
                raise ValueError(f"Tool annotation requires {flag}")
    return labels


def reviewed_training_exclusions(path, source, policy_path=None):
    """Bind input-only exclusion decisions to original training rows."""
    if not path:
        return {}
    entries = json.loads(project_path(path).read_text())
    policy = json.loads(project_path(policy_path).read_text()) if policy_path else None
    result = {}
    for entry in entries:
        binding = entry["lineage"]
        if (
            entry["reason"]
            not in {
                "empty_timeline",
                "insufficient_clinical_information",
                "demographics_only",
                "no_clinical_timeline_values",
            }
            or binding["split"] != "train"
            or binding["task_id"] not in PREDICTIONS
            or Path(binding["source_file"]).resolve() != source / "train.jsonl"
            or binding["source_row"] in result
        ):
            raise ValueError("Invalid reviewed empty-training exclusion")
        if entry["reason"] == "insufficient_clinical_information" and policy is None:
            raise ValueError("Information exclusions require explicit policy")
        result[binding["source_row"]] = {
            **binding,
            "_reason": entry["reason"],
            "_reasons": entry.get("reasons", ["reviewed_empty_m105_timeline"]),
            "_policy": policy[binding["task_id"]] if policy else None,
        }
    return result


def _meaningful_timeline(records):
    descriptors = {"ga_weeks", "gestational_week_bin", "record_type", "subject", "duplicate_source_components"}
    return any(
        any(k not in descriptors and v is not None and v != "" and v != [] and v != {} for k, v in row.items())
        for row in records
    )


def verify_excluded_training_input(original, binding, row_number, protocol):
    """Recheck an existing exclusion against the bound original clinical input."""
    from clinmaia.data.clinical_records import unpack_records

    if (
        original["metadata"]["task_id"] != binding["task_id"]
        or original["metadata"]["sample_id"] != binding["source_sample_id"]
        or row_number != binding["source_row"]
    ):
        raise ValueError("Empty-training exclusion source identity changed")
    payload, _ = clinical_payload(original, protocol)
    if binding["_reason"] == "demographics_only":
        from clinmaia.data.builders.protocol_information import information

        if binding["task_id"] != "M4-06" or not set(information(original, payload)["fields"]) <= {
            "age",
            "gravidity",
            "parity",
            "gestational_age",
        }:
            raise ValueError("Excluded hemorrhage input contains additional clinical evidence")
        return
    if binding["_reason"] == "insufficient_clinical_information":
        from clinmaia.data.builders.protocol_information import information

        info = information(original, payload)
        reasons = [f"{key}_below_{minimum}" for key, minimum in binding["_policy"].items() if info[key] < minimum]
        if not reasons or reasons != binding["_reasons"]:
            raise ValueError("Information exclusion differs from actual clinical input")
        return
    if binding["_reason"] == "no_clinical_timeline_values":
        snapshots = [
            e["content"]
            for e in payload["evidence_items"]
            if isinstance(e.get("content"), dict) and "gestational_age_anchor_available" in e["content"]
        ]
        if binding["task_id"] != "M1-05" or len(snapshots) != 1:
            raise ValueError("Invalid placeholder-timeline exclusion")
        records = unpack_records(snapshots[0]["records"])
        if not records or _meaningful_timeline(records):
            raise ValueError("Excluded prenatal timeline is not solely descriptors")
        return
    if binding["task_id"] != "M1-05":
        raise ValueError("Empty timeline exclusion is only for M1-05")
    snapshots = [
        e["content"]
        for e in payload["evidence_items"]
        if isinstance(e.get("content"), dict) and "gestational_age_anchor_available" in e["content"]
    ]
    if len(snapshots) != 1 or unpack_records(snapshots[0]["records"]):
        raise ValueError("Excluded input does not have an empty prenatal timeline")


def reviewed_prediction_contract(original, reference, value, lineage, protocol):
    """Bind supervision and input availability to a reviewed source case."""
    if protocol["profile"] != PROFILE:
        raise ValueError(f"Unsupported general-obstetrics protocol: {protocol['profile']}; expected {PROFILE}")
    meta = original["metadata"]
    task = meta["task_id"]
    review = reference["prediction_review"]
    if not isinstance(review["reviewed_by"], str) or not review["reviewed_by"].strip():
        raise ValueError("Prediction contract requires a named reviewer")
    if (
        review["source_sample_id"] != meta["sample_id"]
        or review["source_episode_ref"] != lineage["source_episode_ref"]
        or not review["source_episode_ref"]
        or review["target_field"] != protocol["prediction_targets"][task]["field"]
        or type(review["reference"]) is not type(value)
        or review["reference"] != value
    ):
        raise ValueError("Reviewed prediction target or source identity differs")

    def timestamp(value):
        time = datetime.fromisoformat(value)
        if time.utcoffset() is None:
            raise ValueError("Reviewed evidence times require an explicit UTC offset")
        return time

    prediction_time = timestamp(review["prediction_time"])
    evidence = parse_user(original)["evidence_items"]
    evidence_ids = [item["evidence_id"] for item in evidence]
    available = review["evidence_available_at"]
    if len(set(evidence_ids)) != len(evidence_ids) or set(available) != set(evidence_ids):
        raise ValueError("Prediction review must cover the exact source evidence IDs")
    if any(timestamp(value) > prediction_time for value in available.values()):
        raise ValueError("Input evidence became available after prediction time")
    cutoff = {
        "M1-05": "before_28_gestational_weeks",
        "M4-02": "first_explicit_tolac_assessment",
        "M4-06": "preoperative",
    }[task]
    if review["input_cutoff"] != cutoff:
        raise ValueError("Input cutoff differs from the manuscript task definition")
    if task == "M1-05" and not 0 <= review["latest_input_gestational_week"] < 28:
        raise ValueError("Spontaneous preterm-birth inputs must precede 28 gestational weeks")
    if task == "M4-06" and (
        review["population"] != "placenta_praevia"
        or review["threshold"] != {"comparison": ">=", "value": 1000, "unit": "mL"}
    ):
        raise ValueError("M4-06 requires reviewed placenta-praevia cases and blood loss >=1000 mL")
