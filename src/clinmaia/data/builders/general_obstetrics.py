"""Convert reviewed clinical JSONL and protected references into general-obstetrics datasets."""

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from clinmaia.clinical.general_obstetrics import (
    PROFILE,
    clinical_payload,
    contained_media,
    dumps,
    load_protocol,
    make_row,
    read_jsonl,
    validate_row,
    write_json,
)
from clinmaia.config import load_yaml
from clinmaia.data.builders.protocol_provenance import protocol_build_source_paths
from clinmaia.data.builders.protocol_review import (
    project_path,
    reviewed_annotation,
    reviewed_prediction_contract,
    reviewed_training_exclusions,
    unique_index,
    verify_excluded_training_input,
)


def copy_media(original, media_root, output, media_map, ledger):
    """Copy each source image once and record its original path."""
    images = []
    for block in original["messages"][1]["content"]:
        if block.get("type") != "image":
            continue
        actual = contained_media(media_root, block["image"])
        if actual not in media_map:
            relative = f"media/image-{len(media_map) + 1:06d}{actual.suffix.lower()}"
            target = output / relative
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(actual, target)
            media_map[actual] = relative
            ledger.write(dumps({"image": relative, "source": str(actual), "bytes": actual.stat().st_size}) + "\n")
        images.append({"type": "image", "image": media_map[actual]})
    return images


def prediction_reference(
    split,
    sample_id,
    task,
    metadata,
    patient,
    lineage,
    dispositions,
    references,
    source_private,
    hva_references,
    hva_reference_path,
):
    """Resolve a label only after checking the frozen case and partition binding."""
    if split != "hva100":
        disposition = dispositions[sample_id,]
        if disposition["destination"] != split or disposition["patient"] != patient:
            raise ValueError("Source disposition and patient binding disagree")
        frozen_split = next(
            (
                lineage[field]
                for field in ("split", "registry_split", "source_split", "partition")
                if lineage.get(field)
            ),
            None,
        )
        frozen_split = {"train_specialist": "train", "train_mdt": "train"}.get(frozen_split, frozen_split)
        if frozen_split != split:
            raise ValueError("Source patient split differs from selected partition")
        ref = references[sample_id,]
        if ref["task_id"] != task or ref["instance_id"] != metadata["source_instance_id"]:
            raise ValueError("Prediction reference identity mismatch")
        reference = ref["reference"]
        reference_status = ref["label_status"]
        reference_source = str(source_private / "references.jsonl")
    else:
        ref = hva_references[task, metadata["hva_review_case_id"]]
        reference = ref["adjudicated_reference_label"]
        if reference is None:
            reference = ref["original_reference_label"]
        reference_status = (
            "human_adjudicated"
            if ref["adjudicated_reference_label"] is not None
            else "fixed_panel_original_reference_known_limitations"
        )
        reference_source = str(hva_reference_path)
    return reference, reference_status, reference_source, ref


def build(config):
    """Build a new protocol version from reviewed source rows and protected labels."""
    for key, default in (
        ("include_diagnosis", True),
        ("include_tool_selection", False),
        ("export_annotation_inputs", False),
    ):
        if type(config.get(key, default)) is not bool:
            raise ValueError(f"{key} must be a YAML boolean")
    source = project_path(config["source_root"]).resolve(strict=True)
    source_private = project_path(config["source_private_root"]).resolve(strict=True)
    output = project_path(config["output_root"]).resolve()
    private = project_path(config["private_root"]).resolve()
    if output.exists() or private.exists():
        raise FileExistsError("Use new output and private directories; existing data is never overwritten")
    if output == private or output.is_relative_to(private) or private.is_relative_to(output):
        raise ValueError("Public data and protected labels require separate directories")
    source_review = json.loads((source / "REVIEW.json").read_text())
    if source_review.get("training_allowed") is not True or not (source / "READY").is_file():
        raise ValueError("Source clinical view has not passed its existing research review")
    if config.get("protocol_dir") is not None:
        raise ValueError("Only the packaged clinical protocol is supported")
    protocol = load_protocol(config.get("protocol_profile", PROFILE))
    task_types = ["prediction"]
    if config.get("include_diagnosis", True):
        task_types.append("diagnosis")
    recovery_file = config.get("training_recoveries")
    if protocol["profile"] == PROFILE and recovery_file:
        raise ValueError("v3 consumes final reviewed inputs; apply source corrections before prediction review")
    recoveries = json.loads(project_path(recovery_file).read_text()) if recovery_file else {}
    consumed_recoveries = set()
    if config.get("include_tool_selection", False):
        task_types.append("tool_selection")
    annotations = {}
    for kind in ("diagnosis", "tool_selection"):
        name = config.get(f"{kind}_annotations")
        if name and kind not in task_types:
            raise ValueError("Tool annotations supplied while tool selection is disabled")
        annotations[kind] = unique_index(project_path(name), ("source_sample_id", "split")) if name else {}
    consumed = defaultdict(set)
    lineage = unique_index(source_private / "source_lineage.jsonl", ("task_id", "instance_id"))
    dispositions = unique_index(source_private / "dispositions.jsonl", ("sample_id",))
    references = unique_index(source_private / "references.jsonl", ("sample_id",))
    excluded = set(json.loads((source_private / "excluded_patients.json").read_text()))
    training_exclusions = reviewed_training_exclusions(
        config.get("training_exclusions", config.get("empty_training_exclusions")),
        source,
        config.get("training_information_policy"),
    )
    consumed_training_exclusions = set()
    hva_reference_path = project_path(config["hva_reference_file"]).resolve(strict=True)
    hva_references = unique_index(hva_reference_path, ("task_id", "review_case_id"))
    hva_patients = set()
    hva_file = source / "hva100/all_300_inputs.jsonl"
    for row in read_jsonl(hva_file):
        meta = row["metadata"]
        person = lineage[meta["task_id"], meta["source_instance_id"]]["internal_patient_id"]
        if person not in excluded:
            raise ValueError("Fixed HVA patient absent from source training/development exclusions")
        hva_patients.add(person)

    os.umask(0o077)
    output.mkdir(parents=True)
    private.mkdir(parents=True)
    write_json(output / "PROTOCOL.json", protocol)
    write_json(private / "build_config.json", config)
    write_json(
        private / "BUILD_SOURCES.json",
        [
            {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in protocol_build_source_paths(Path(__file__).resolve().parents[4])
        ],
    )
    shutil.copyfile(source_private / "excluded_patients.json", private / "excluded_patients.json")
    counts, pending, label_counts, removals, exclusion_counts = Counter(), Counter(), Counter(), Counter(), Counter()
    patients, original_counts = defaultdict(set), Counter()
    seen, source_seen, media_map = set(), set(), {}
    with ExitStack() as stack:
        public = {
            part: stack.enter_context((output / f"{part}.jsonl").open("x"))
            for part in ("train", "val", "test", "hva100")
        }
        ledgers = {
            name: stack.enter_context((private / f"{name}.jsonl").open("x"))
            for name in (
                "lineage",
                "references",
                "pending_annotations",
                "input_changes",
                "used_annotations",
                "media_lineage",
                "excluded_inputs",
            )
        }
        annotation_inputs = (
            stack.enter_context((private / "annotation_inputs.jsonl").open("x"))
            if config.get("export_annotation_inputs", False)
            else None
        )
        for split in public:
            input_file = hva_file if split == "hva100" else source / f"{split}.jsonl"
            media_root = source / "hva100" if split == "hva100" else source
            for row_number, original in enumerate(read_jsonl(input_file), 1):
                meta = original["metadata"]
                task, sid = meta["task_id"], meta["sample_id"]
                if (
                    task not in protocol["prediction_targets"]
                    or (split, task, meta["source_instance_id"]) in source_seen
                ):
                    raise ValueError("Unexpected task or duplicate source input")
                source_seen.add((split, task, meta["source_instance_id"]))
                source_lineage = lineage[task, meta["source_instance_id"]]
                patient = source_lineage["internal_patient_id"]
                if not patient:
                    raise ValueError("Missing patient identity")
                original_counts[f"{split}/{task}"] += 1
                if split == "train" and row_number in training_exclusions:
                    binding = training_exclusions[row_number]
                    verify_excluded_training_input(original, binding, row_number, protocol)
                    if binding["patient"] != patient or binding["source_episode_ref"] != source_lineage.get(
                        "source_episode_ref"
                    ):
                        raise ValueError("Excluded patient or episode binding changed")
                    ledgers["excluded_inputs"].write(
                        dumps(
                            {
                                "source_sample_id": sid,
                                "source_file": str(input_file),
                                "source_row": row_number,
                                "patient": patient,
                                "source_episode_ref": binding["source_episode_ref"],
                                "split": split,
                                "task_id": task,
                                "reasons": binding["_reasons"],
                            }
                        )
                        + "\n"
                    )
                    consumed_training_exclusions.add(row_number)
                    continue
                if split == "val":
                    val_ref = references[sid,]
                    reasons = []
                    if patient in hva_patients:
                        reasons.append("fixed_hva_patient")
                    if val_ref.get("source_conflict_patient"):
                        reasons.append("source_conflict_patient")
                    if val_ref.get("label_status") == "provisional":
                        reasons.append("provisional_reference")
                    if type(val_ref.get("reference")) is not bool:
                        reasons.append("missing_prediction_reference")
                    if reasons:
                        exclusion_counts.update(reasons)
                        ledgers["excluded_inputs"].write(
                            dumps(
                                {
                                    "source_sample_id": sid,
                                    "source_file": str(input_file),
                                    "source_row": row_number,
                                    "patient": patient,
                                    "split": split,
                                    "task_id": task,
                                    "reasons": reasons,
                                }
                            )
                            + "\n"
                        )
                        continue
                if split == "train" and patient in excluded:
                    raise ValueError("Excluded patient in training")
                reference, reference_status, reference_source, ref = prediction_reference(
                    split,
                    sid,
                    task,
                    meta,
                    patient,
                    source_lineage,
                    dispositions,
                    references,
                    source_private,
                    hva_references,
                    hva_reference_path,
                )
                if reference is not None and type(reference) is not bool:
                    raise ValueError("Prediction reference must be boolean or explicitly missing")
                if split == "train" and reference is None:
                    raise ValueError("Training source is missing prediction supervision")
                reviewed_prediction_contract(original, ref, reference, source_lineage, protocol)
                patients[split].add(patient)
                payload, removed = clinical_payload(original, protocol)
                if split == "train" and sid in recoveries:
                    from clinmaia.data.builders.protocol_recovery import apply_recovery

                    repair = recoveries[sid]
                    binding = repair["lineage"]
                    if (
                        binding["source_row"] != row_number
                        or binding["patient"] != patient
                        or binding["source_episode_ref"] != source_lineage.get("source_episode_ref")
                        or Path(binding["source_file"]).resolve() != input_file
                    ):
                        raise ValueError("Recovery patient, episode or original row mismatch")
                    payload = apply_recovery(payload, original, repair)
                    consumed_recoveries.add(sid)
                removals.update(item["path"].rsplit("/", 1)[-1] for item in removed)
                ledgers["input_changes"].write(
                    dumps(
                        {
                            "source_file": str(input_file),
                            "source_row": row_number,
                            "source_sample_id": sid,
                            "removed_or_replaced": removed,
                        }
                    )
                    + "\n"
                )
                images = copy_media(original, media_root, output, media_map, ledgers["media_lineage"])
                binding = {
                    "source_sample_id": sid,
                    "patient": patient,
                    "source_episode_ref": source_lineage.get("source_episode_ref"),
                    "split": split,
                    "protocol_version": protocol["protocol_version"],
                    "source_file": str(input_file),
                    "source_row": row_number,
                }
                for kind in task_types:
                    annotation = None
                    if kind == "prediction":
                        answer = (
                            {protocol["prediction_targets"][task]["field"]: reference}
                            if reference is not None
                            else None
                        )
                        status = reference_status if answer is not None else "missing_prediction_reference"
                    else:
                        annotation_key = (sid, split)
                        annotation = annotations[kind].get(annotation_key)
                        answer = (
                            reviewed_annotation(annotation, binding, payload, kind, protocol)
                            if annotation is not None
                            else None
                        )
                        status = "human_verified" if annotation is not None else "pending_current_evidence_annotation"
                        if annotation is not None:
                            consumed[kind].add(annotation_key)
                    row = make_row(protocol, kind, meta, split, payload, images, answer if split == "train" else None)
                    sample = row["metadata"]["sample_id"]
                    if sample in seen:
                        raise ValueError("Duplicate generated sample")
                    seen.add(sample)
                    supervised = split == "train" and answer is not None
                    validate_row(row, protocol, output, supervised=supervised)
                    ledgers["lineage"].write(
                        dumps(
                            {
                                "sample_id": sample,
                                **binding,
                                "task_type": kind,
                                "task_id": task,
                                "source_lineage": source_lineage,
                            }
                        )
                        + "\n"
                    )
                    ledgers["references"].write(
                        dumps(
                            {
                                "sample_id": sample,
                                "split": split,
                                "task_type": kind,
                                "task_id": task,
                                "answer": answer,
                                "label_status": status,
                                "reference_source": reference_source
                                if kind == "prediction"
                                else config.get(f"{kind}_annotations"),
                                "source_reference": ref if kind == "prediction" else None,
                            }
                        )
                        + "\n"
                    )
                    if annotation is not None:
                        ledgers["used_annotations"].write(dumps({"sample_id": sample, "annotation": annotation}) + "\n")
                    if answer is None and kind != "prediction":
                        pending[f"{split}/{kind}"] += 1
                        ledgers["pending_annotations"].write(
                            dumps(
                                {
                                    **binding,
                                    "sample_id": sample,
                                    "task_type": kind,
                                    "task_id": task,
                                    "labels": None,
                                    "label_status": status,
                                    "evidence_ids": [e["evidence_id"] for e in payload["evidence_items"]],
                                    "reason": "No reviewed current-input annotation; legacy discharge labels were not converted",
                                }
                            )
                            + "\n"
                        )
                        if annotation_inputs is not None:
                            annotation_inputs.write(dumps(row) + "\n")
                    if split != "train" or supervised:
                        public[split].write(dumps(row) + "\n")
                        counts[f"{split}/{kind}/{task}"] += 1
                    if answer is not None:
                        label_counts[f"{split}/{kind}/{dumps(answer)}"] += 1
            print(
                f"Generated {split}: {sum(v for k, v in counts.items() if k.startswith(split + '/'))} rows", flush=True
            )
    for kind, supplied in annotations.items():
        if supplied.keys() != consumed[kind]:
            raise ValueError(f"Unused {kind} annotations: wrong sample, split, or source dataset")
    if consumed_recoveries != recoveries.keys():
        raise ValueError("Unused training recovery")
    if recovery_file:
        shutil.copyfile(project_path(recovery_file), private / "training_recoveries.json")
    if consumed_training_exclusions != training_exclusions.keys():
        raise ValueError("Reviewed training exclusions were not fully consumed")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test"), ("train", "hva100"), ("val", "hva100")):
        if patients[left] & patients[right]:
            raise ValueError(f"Cross-task patient leakage: {left}/{right}")
    if sum(v for k, v in original_counts.items() if k.startswith("train/")) != source_review["train_rows"]:
        raise ValueError("Source training membership count changed")
    manifest = {
        "profile": protocol["profile"],
        "protocol_version": protocol["protocol_version"],
        "status": "GENERATED_PENDING_RESULT_AUDIT",
        "training_allowed": False,
        "requested_task_types": task_types,
        "available_supervised_task_types": sorted({k.split("/")[1] for k in counts if k.startswith("train/")}),
        "counts": dict(counts),
        "source_counts": dict(original_counts),
        "training_exclusion_counts": {"reviewed_training_input_exclusions": len(consumed_training_exclusions)},
        "pending_annotations": dict(pending),
        "source_root": str(source),
        "source_private_root": str(source_private),
        "private_root": str(private),
        "media_files": len(media_map),
        "patient_counts": {k: len(v) for k, v in patients.items()},
        "allowed_test_hva_patient_overlap": len(patients["test"] & patients["hva100"]),
        "removed_fields": dict(removals),
        "development_exclusion_reasons_nonexclusive": dict(exclusion_counts),
        "development_selection": "Original val partition excluding fixed HVA patients, source conflicts, provisional or missing prediction references; full test retained",
        "checksums_computed": False,
        "clinical_review": (
            "Source prediction reviews bind task targets, population and evidence availability; generated results require an independent audit"
            if protocol["profile"] == PROFILE
            else "Historical v2 migration preserves source labels and temporal limitations"
        ),
        "diagnosis_target": "current_diagnosis",
        "training_started": False,
        "recovered_training_cases": len(consumed_recoveries),
    }
    write_json(private / "label_distribution.json", dict(label_counts))
    write_json(output / "MANIFEST.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_yaml(args.config)
    build(config)


if __name__ == "__main__":
    main()
