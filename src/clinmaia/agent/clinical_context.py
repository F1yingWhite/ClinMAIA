"""Deterministic clinical facts and bounded model views; tool inputs stay intact."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from typing import Any

from .schemas import EvidenceItem

TIME_KEYS = (
    "observed_at",
    "timestamp",
    "time",
    "date",
    "report_time",
    "report_date",
    "reportDt",
    "examTime",
    "testTime",
    "testDate",
    "recordTime",
    "createTime",
)
NAME_KEYS = ("item_name", "testItemName", "itemName", "test_name", "name", "examItem", "examinationItem")
VALUE_KEYS = ("result_num", "testResult", "result", "value")
FLAG_KEYS = ("abnormal_flag", "abnormalFlag", "high_low_flag", "flag", "resultFlag")
SERIES_TIME_KEYS = ("times", "timestamps", "sequence_times", "vital_times", "bleeding_times", "cervical_dilation_times")
SKIP_KEYS = {
    "raw",
    "index",
    "index_prompt",
    "total_reports",
    "source_paths",
    "ground_truth",
    "labels",
    "label",
    "evaluation_hint",
    "expected_output",
}


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def first(data: Any, keys: tuple[str, ...], default: Any = "") -> Any:
    if isinstance(data, dict):
        for key in keys:
            if data.get(key) is not None and data[key] != "":
                return data[key]
    return default


def time_key(value: Any) -> float:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=parsed.tzinfo or UTC).timestamp()
    except (ValueError, TypeError, OverflowError):
        return float("-inf")


def is_abnormal(value: Any) -> bool:
    flag = first(value, FLAG_KEYS, None)
    if isinstance(flag, bool):
        return flag
    return flag is not None and str(flag).strip().upper() not in {
        "",
        "N",
        "NORMAL",
        "正常",
        "0",
        "FALSE",
        "NONE",
        "阴性",
        "NEGATIVE",
        "-",
    }


def subject_for(path: str, value: Any, inherited: str = "unknown") -> str:
    explicit = str(first(value, ("subject", "subject_type", "patient_type"))).lower()
    if explicit in {"mother", "fetus", "neonate"}:
        return explicit
    source = str(first(value, ("source_ref", "source_table"))).lower()
    text = f"{explicit} {source} {path.lower()}"
    if any(s in text for s in ("neonat", "newborn", "新生儿")):
        return "neonate"
    if any(s in text for s in ("fetal", "intrauterine", "prenatal", "胎儿")):
        return "fetus"
    if any(s in text for s in ("maternal", "mom", "pregnancy", "postpartum", "母体")):
        return "mother"
    return inherited


def report_chunks(text: str, target: int = 1000) -> list[str]:
    parts = re.findall(r"[^。；;\n]+[。；;\n]*|[。；;\n]+", text)
    chunks, current = [], ""
    for part in parts:
        if current and len(current) + len(part) > target:
            chunks.append(current)
            current = ""
        current += part
    if current:
        chunks.append(current)
    return chunks or [text]


def bounded_value(value: Any, *, text_limit: int = 700, path: str = "", omissions: dict | None = None) -> Any:
    """Preserve scalar values, expose statistics/coverage instead of long arrays."""
    omissions = omissions if omissions is not None else {}
    if isinstance(value, str):
        if len(value) <= text_limit:
            return value
        omissions[path] = {"original_chars": len(value), "shown_chars": text_limit}
        # Both ends help retain report conclusions usually found at the end.
        half = text_limit // 2
        return value[:half] + " …[原文可按证据ID补取]… " + value[-half:]
    if isinstance(value, dict):
        times = first(value, SERIES_TIME_KEYS, None)
        if isinstance(times, list) and len(times) > 8 and all(time_key(t) != float("-inf") for t in times):
            ordered = sorted(range(len(times)), key=lambda i: time_key(times[i]))
            channels = {}
            for key, values in value.items():
                if isinstance(values, list) and len(values) == len(times) and key not in SERIES_TIME_KEYS:
                    numeric = [
                        i
                        for i in ordered
                        if isinstance(values[i], (int, float))
                        and not isinstance(values[i], bool)
                        and math.isfinite(values[i])
                    ]
                    if numeric:
                        channels[key] = {
                            "count": len(values),
                            "valid_count": len(numeric),
                            "first": {"time": times[numeric[0]], "value": values[numeric[0]]},
                            "latest": {"time": times[numeric[-1]], "value": values[numeric[-1]]},
                            "minimum": min(values[i] for i in numeric),
                            "maximum": max(values[i] for i in numeric),
                        }
            if channels:
                omissions[path] = {"original_items": len(times), "full_data_available": True}
                return {
                    "series_summary": channels,
                    "metadata": {
                        k: bounded_value(v, text_limit=text_limit, path=f"{path}.{k}", omissions=omissions)
                        for k, v in value.items()
                        if not isinstance(v, list)
                    },
                }
        return {
            str(k): bounded_value(v, text_limit=text_limit, path=f"{path}.{k}", omissions=omissions)
            for k, v in value.items()
            if k not in {"raw", "index", "index_prompt", "total_reports"}
        }
    if isinstance(value, (list, tuple)):
        if len(value) <= 8:
            return [
                bounded_value(v, text_limit=text_limit, path=f"{path}[{i}]", omissions=omissions)
                for i, v in enumerate(value)
            ]
        numeric_items: list[int | float] = [
            v for v in value if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        ]
        omissions[path] = {"original_items": len(value), "shown_items": 0, "full_data_available": True}
        if len(numeric_items) == len(value):
            return {
                "count": len(value),
                "first": value[0],
                "latest": value[-1],
                "minimum": min(value),
                "maximum": max(value),
                "change": value[-1] - value[0],
                "order": "source_order; timestamps must be checked before interpreting trend",
            }
        return {
            "count": len(value),
            "first": bounded_value(value[0], text_limit=text_limit, path=path + "[0]", omissions=omissions),
            "latest": bounded_value(value[-1], text_limit=text_limit, path=path + "[-1]", omissions=omissions),
            "full_data_available": True,
        }
    return value


def evidence_view(item: Any, *, planning: bool = False) -> dict:
    data = item.model_dump() if hasattr(item, "model_dump") else dict(item)
    content = data.get("content")
    if isinstance(content, dict) and content.get("time_basis") == "relative_anchor":
        content = {k: v for k, v in content.items() if k != "report_time"}
    if isinstance(content, dict) and "prediction_task_id" in content:
        data["content"] = {"prediction_task_id": content["prediction_task_id"], "input_available": True}
        return data
    omissions: dict = {}
    paths = data.get("source_paths", [])
    if len(paths) > 4:
        data["source_paths"] = paths[:4]
        omissions["source_paths"] = {"original_items": len(paths), "shown_items": 4}
    data["content"] = bounded_value(content, text_limit=350 if planning else 1200, omissions=omissions)
    data["summary"] = bounded_value(data.get("summary", ""), text_limit=350, path="summary", omissions=omissions)
    if omissions:
        data["coverage"] = {"complete": False, "omissions": omissions, "retrieve_by": data.get("evidence_id")}
    return data


def atomic_evidence(originals: list[EvidenceItem], *, decision_time: str = "") -> tuple[list[EvidenceItem], dict]:
    """Split records without discarding clinical scalars; deduplicate with provenance."""
    facts: list[EvidenceItem] = []
    seen: dict[str, EvidenceItem] = {}
    cutoff = time_key(decision_time)
    future_count = 0
    duplicate_count = 0

    def emit(path: str, value: Any, kind: str, subject: str, observed: str):
        nonlocal future_count, duplicate_count
        if value is None or value == "" or value == [] or value == {}:
            return
        subject = subject_for(path, value, subject)
        observed = str(first(value, TIME_KEYS, observed))
        if isinstance(value, dict) and value.get("time_basis") == "relative_anchor":
            observed = ""
        if not observed:
            match = re.search(r"(?<!\d)(20\d{2}[-/]\d{2}[-/]\d{2})(?!\d)", path)
            if match:
                observed = match.group(1).replace("/", "-")
        if decision_time and cutoff != float("-inf") and time_key(observed) > cutoff:
            future_count += 1
            return
        if decision_time and cutoff != float("-inf"):
            value = filter_at_time(value, decision_time, observed)
        name = first(value, NAME_KEYS)
        result = first(value, VALUE_KEYS, None)
        unit = str(first(value, ("unit", "testUnit", "units")))
        # Deduplicate equivalent normalized/raw observations only when identity is known.
        identity = (
            [subject, observed, name, result, unit, first(value, FLAG_KEYS)]
            if name and result is not None
            else [subject, observed, value]
        )
        marker = hashlib.sha256(encode(identity).encode()).hexdigest()
        if marker in seen:
            existing = seen[marker]
            if path not in existing.source_paths:
                existing.source_paths.append(path)
            duplicate_count += 1
            return
        omissions: dict = {}
        summary_source = (
            {k: v for k, v in value.items() if k != "report_time"}
            if isinstance(value, dict) and value.get("time_basis") == "relative_anchor"
            else value
        )
        summary_value = bounded_value(summary_source, text_limit=160, omissions=omissions)
        summary = encode(summary_value)
        keywords = list(dict.fromkeys([str(name)] if name else []))
        item = EvidenceItem(
            evidence_id=f"fact_{kind}_{len(facts) + 1:05d}",
            evidence_type=kind,
            summary=summary[:450],
            content=value,
            source_path=path,
            source_paths=[path],
            subject=subject,
            observed_at=observed,
            unit=unit,
            abnormal=is_abnormal(value),
            keywords=keywords,
        )
        facts.append(item)
        seen[marker] = item

    def walk(path: str, value: Any, kind: str, subject: str = "unknown", observed: str = ""):
        subject = subject_for(path, value, subject)
        observed = str(first(value, TIME_KEYS, observed))
        if isinstance(value, list):
            if any(isinstance(v, dict) for v in value):
                for i, child in enumerate(value):
                    walk(f"{path}[{i}]", child, kind, subject, observed)
            else:
                emit(path, value, kind, subject, observed)
            return
        if isinstance(value, dict):
            if isinstance(first(value, SERIES_TIME_KEYS, None), list):
                emit(path, value, kind, subject, observed)
                return
            # An observation/report/event with named scalar fields is one evidence record.
            children = {k: v for k, v in value.items() if isinstance(v, (dict, list)) and k not in SKIP_KEYS}
            scalars = {k: v for k, v in value.items() if not isinstance(v, (dict, list)) and k not in SKIP_KEYS}
            narratives = {k: v for k, v in scalars.items() if isinstance(v, str) and len(v) > 1500}
            if narratives:
                scalars = {k: v for k, v in scalars.items() if k not in narratives}
                for key, text in narratives.items():
                    chunks = report_chunks(text)
                    for i, chunk in enumerate(chunks):
                        emit(
                            f"{path}.{key}#part={i + 1}",
                            {
                                "report_excerpt": chunk,
                                "part": i + 1,
                                "part_count": len(chunks),
                                "report_metadata": scalars,
                            },
                            kind,
                            subject,
                            observed,
                        )
            if scalars:
                emit(path, scalars, kind, subject, observed)
            for key, child in children.items():
                walk(f"{path}.{key}", child, kind, subject, observed)
            return
        if isinstance(value, str) and len(value) > 1500:
            chunks = report_chunks(value)
            for i, chunk in enumerate(chunks):
                emit(
                    f"{path}#part={i + 1}",
                    {"report_excerpt": chunk, "part": i + 1, "part_count": len(chunks)},
                    kind,
                    subject,
                    observed,
                )
        else:
            emit(path, value, kind, subject, observed)

    for item in originals:
        path = item.source_path
        if any(
            part in {"ground_truth", "labels", "label", "evaluation_hint", "expected_output"}
            for part in re.split(r"[.\[\]]", path)
        ):
            continue
        # Lab raw records contain every result; index/preview would duplicate them.
        if path == "structured.labs" and isinstance(item.content, dict) and item.content.get("raw"):
            walk(path + ".raw", item.content["raw"], item.evidence_type)
            for k, v in item.content.items():
                if k not in SKIP_KEYS:
                    walk(path + "." + k, v, item.evidence_type)
        elif path == "structured.reports.lab_index":
            continue
        else:
            walk(path, item.content, item.evidence_type)
    groups: dict[tuple, list[EvidenceItem]] = {}
    for item in facts:
        name = first(item.content, NAME_KEYS)
        result = first(item.content, VALUE_KEYS, None)
        try:
            number = float(result)
        except (ValueError, TypeError):
            continue
        if name and math.isfinite(number) and time_key(item.observed_at) != float("-inf"):
            groups.setdefault((item.subject, item.evidence_type, str(name), item.unit), []).append(item)
    trends: list[EvidenceItem] = []
    for (subject, kind, name, unit), observations in groups.items():
        if len(observations) < 2:
            continue
        observations.sort(key=lambda i: time_key(i.observed_at))
        values = [float(first(i.content, VALUE_KEYS)) for i in observations]
        refs = list(
            dict.fromkeys(
                [
                    observations[0].evidence_id,
                    observations[-1].evidence_id,
                    observations[values.index(min(values))].evidence_id,
                    observations[values.index(max(values))].evidence_id,
                ]
            )
        )
        content = {
            "kind": "observation_trend",
            "name": name,
            "unit": unit,
            "count": len(values),
            "first": {"time": observations[0].observed_at, "value": first(observations[0].content, VALUE_KEYS)},
            "latest": {"time": observations[-1].observed_at, "value": first(observations[-1].content, VALUE_KEYS)},
            "minimum": min(values),
            "maximum": max(values),
            "change": values[-1] - values[0],
            "abnormal_count": sum(i.abnormal for i in observations),
            "evidence_refs": refs,
            "complete_record_count": len(observations),
        }
        trends.append(
            EvidenceItem(
                evidence_id=f"trend_{kind}_{len(trends) + 1:05d}",
                evidence_type=kind,
                content=content,
                summary=encode(content)[:450],
                keywords=[name],
                source_path="derived.observation_trend",
                source_paths=[i.source_path for i in observations],
                subject=subject,
                unit=unit,
                observed_at=observations[-1].observed_at,
                abnormal=any(i.abnormal for i in observations),
            )
        )
    facts.extend(trends)
    facts.sort(key=lambda item: (time_key(item.observed_at), item.evidence_id))
    return facts, {
        "version": 1,
        "fact_count": len(facts),
        "duplicates_merged": duplicate_count,
        "future_records_excluded": future_count,
        "decision_time": decision_time,
        "unknown_time_count": sum(not i.observed_at for i in facts),
        "time_filter_applied": bool(decision_time and cutoff != float("-inf")),
    }


def filter_at_time(
    value: Any, cutoff: str, inherited_time: str = "", stats: dict | None = None, *, container_only: bool = False
) -> Any:
    """Apply an explicit decision cutoff while retaining unmodified included values."""
    observed = "" if container_only else str(first(value, TIME_KEYS, inherited_time))
    if observed and time_key(observed) > time_key(cutoff):
        if stats is not None:
            stats["future_records_excluded"] = stats.get("future_records_excluded", 0) + 1
        return None
    if isinstance(value, dict):
        times = first(value, SERIES_TIME_KEYS, None)
        indices = None
        if isinstance(times, list):
            indices = [i for i, t in enumerate(times) if time_key(t) <= time_key(cutoff)]
            if stats is not None:
                stats["future_records_excluded"] = stats.get("future_records_excluded", 0) + len(times) - len(indices)
        result = {}
        for key, child in value.items():
            if indices is not None and isinstance(child, list) and len(child) == len(times):
                result[key] = [child[i] for i in indices]
            else:
                filtered = filter_at_time(child, cutoff, observed, stats)
                if filtered is not None:
                    result[key] = filtered
        return result
    if isinstance(value, list):
        return [child for v in value if (child := filter_at_time(v, cutoff, observed, stats)) is not None]
    return value


def rank_evidence(
    items: list[EvidenceItem], keywords: list[str] | None = None, refs: list[str] | None = None
) -> list[EvidenceItem]:
    terms = [t.lower() for t in (keywords or []) if t.strip()]
    refset = set(refs or [])

    def score(item: EvidenceItem):
        text = (item.source_path + " " + encode(item.content) + " " + " ".join(item.keywords)).lower()
        matches = sum(t in text for t in terms)
        return (
            item.evidence_id in refset,
            matches,
            item.abnormal,
            item.source_path == "derived.observation_trend",
            time_key(item.observed_at),
        )

    ranked = sorted(items, key=score, reverse=True)
    # Include representatives of each type/subject, avoiding one large lab panel monopolizing context.
    chosen, remaining, groups = [], [], set()
    for item in ranked:
        group = (item.evidence_type, item.subject)
        if group not in groups:
            chosen.append(item)
            groups.add(group)
        else:
            remaining.append(item)
    return chosen + remaining


def evidence_catalog(items: list[EvidenceItem]) -> dict:
    return {
        "total": len(items),
        "by_type": dict(Counter(i.evidence_type for i in items)),
        "by_subject": dict(Counter(i.subject for i in items)),
        "retrieval": "evidence ID, type, subject, keyword and observed_at time window",
    }


def brief_view(brief: Any, *, stage: str = "department") -> dict:
    data = brief.model_dump() if hasattr(brief, "model_dump") else dict(brief)
    # Selected evidence travels separately in departmental prompts.
    if stage != "planner":
        data.pop("evidence_index", None)
    omissions: dict = {}
    data = {
        k: (
            [bounded_value(v, text_limit=500, path=f"{k}[{i}]", omissions=omissions) for i, v in enumerate(value)]
            if isinstance(value, list)
            else bounded_value(value, text_limit=500, path=k, omissions=omissions)
        )
        for k, value in data.items()
    }
    if omissions:
        data["coverage"] = {"complete": False, "omissions": omissions}
    return data
