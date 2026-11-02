"""Merge reviewed prenatal recovery records."""

import copy

from clinmaia.data.clinical_records import gestational_week_bin, pack_records, unpack_records


def meaningful_timeline(records):
    descriptors = {"ga_weeks", "gestational_week_bin", "record_type", "subject", "duplicate_source_components"}
    return any(
        any(k not in descriptors and v is not None and v != "" and v != [] and v != {} for k, v in row.items())
        for row in records
    )


def apply_recovery(payload, original, repair):
    """Preserve existing evidence and merge only independently verified lab facts."""
    if original["metadata"]["sample_id"] != repair["lineage"]["source_sample_id"]:
        raise ValueError("Recovery source identity mismatch")
    result = copy.deepcopy(payload)
    snapshots = [
        e["content"]
        for e in result["evidence_items"]
        if isinstance(e.get("content"), dict) and "gestational_age_anchor_available" in e["content"]
    ]
    if len(snapshots) != 1:
        raise ValueError("Expected one prenatal timeline")
    snapshot = snapshots[0]
    rows = unpack_records(snapshot["records"])

    def identity(r):
        return (r.get("record_type"), r.get("item_name"), str(r.get("value")), r.get("unit"), r.get("ga_weeks"))

    seen = {identity(r): r for r in rows}
    for item in repair["records"]:
        event = item["event"]
        if identity(event) not in seen:
            rows.append(event)
            seen[identity(event)] = event
        else:
            existing = seen[identity(event)]
            if any(
                existing.get(k) != event.get(k)
                for k in existing.keys() | event.keys()
                if k != "duplicate_source_components"
            ):
                raise ValueError("Deduplication would discard differing clinical fields")
    rows.sort(key=lambda r: (r.get("ga_weeks", -1), str(r.get("record_type")), str(r.get("item_name"))))
    snapshot["records"] = pack_records(rows)
    snapshot["latest_available_gestational_week_bin"] = gestational_week_bin(max(r["ga_weeks"] for r in rows))
    return result
