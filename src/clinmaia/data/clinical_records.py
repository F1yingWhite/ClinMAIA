"""Clinical record encoding, missing-value rules and gestational coverage bins."""

import json

MISSING = {"", "null", "none", "nan", "未知", "不详", "未提供", "-", "--", "/"}


def has(value):
    """Retain the historical missing-value vocabulary, including nested records."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in MISSING
    if isinstance(value, (list, dict)):
        return any(has(v) for v in (value.values() if isinstance(value, dict) else value))
    return True


def pack_records(records):
    """Lossless grouping of repeated clinical column names and descriptions."""
    groups = {}
    shared_keys = {"record_type", "item_code", "item_name", "unit", "subject", "vessel", "fetus_label"}
    for index, record in enumerate(records):
        shared = {k: v for k, v in record.items() if k in shared_keys}
        key = json.dumps(shared, sort_keys=True, ensure_ascii=False)
        group = groups.setdefault(key, {"shared": shared, "record_indices": [], "records": []})
        group["record_indices"].append(index)
        group["records"].append({k: v for k, v in record.items() if k not in shared_keys})
    output = []
    for group in groups.values():
        columns = sorted({k for r in group["records"] for k in r})
        null_columns = [[k for k in columns if k in r and r[k] is None] for r in group["records"]]
        entry = {
            "shared": group["shared"],
            "record_indices": group["record_indices"],
            "columns": columns,
            "rows": [[r.get(k) for k in columns] for r in group["records"]],
        }
        if any(null_columns):
            entry["null_columns"] = null_columns
        output.append(entry)
    return {"record_count": len(records), "record_groups": output}


def unpack_records(value):
    """Expand the reviewed row, record-group or column-group representation."""
    if isinstance(value, list):
        return value
    if "column_groups" in value:
        result = [None] * value["record_count"]
        next_index = 0
        for group in value["column_groups"]:
            if "row_count" in group:
                indices = list(range(next_index, next_index + group["row_count"]))
                next_index += group["row_count"]
            else:
                indices = [i for start, end in group["index_ranges"] for i in range(start, end + 1)]
            for offset, index in enumerate(indices):
                record = dict(group["shared"])
                for key, column in group["columns"].items():
                    if isinstance(column, list):
                        item = column[offset]
                    elif "runs" in column:
                        position = 0
                        for run_value, count in column["runs"]:
                            position += count
                            if offset < position:
                                item = run_value
                                break
                        else:
                            raise ValueError("Invalid run-length column")
                    elif "scale" in column:
                        item = column["values"][offset]
                        if item is not None:
                            item = round(item * column["scale"], 3)
                    elif "lookup" in column:
                        item = value["dictionaries"][column["lookup"]][column["indices"][offset]]
                    elif "constant" in column:
                        item = column["constant"]
                    else:
                        item = column["dictionary"][column["indices"][offset]]
                    if item is not None:
                        record[key] = item
                result[index] = record
        return sorted(result, key=lambda r: r["ga_weeks"]) if value.get("order") == "gestational_age" else result
    if "record_groups" in value:
        result = [None] * value["record_count"]
        for group in value["record_groups"]:
            null_rows = group.get("null_columns")
            for offset, (index, row) in enumerate(zip(group["record_indices"], group["rows"], strict=True)):
                explicit_nulls = set(null_rows[offset]) if null_rows is not None else set()
                result[index] = {
                    **group["shared"],
                    **{
                        k: v
                        for k, v in zip(group["columns"], row, strict=True)
                        if v is not None or k in explicit_nulls
                    },
                }
        return result
    null_rows = value.get("null_columns")
    return [
        {
            k: v
            for k, v in zip(value["columns"], row, strict=True)
            if v is not None or (null_rows is not None and k in null_rows[offset])
        }
        for offset, row in enumerate(value["rows"])
    ]


def gestational_week_bin(ga_weeks: float) -> int | str:
    """Use the original 16/20/24/28/32-week evidence bins, not prediction windows."""
    for boundary in (16, 20, 24, 28, 32):
        if ga_weeks <= boundary:
            return boundary
    return ">32"
