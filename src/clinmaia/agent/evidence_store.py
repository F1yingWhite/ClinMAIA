from __future__ import annotations

import copy
import hmac
import json
import re
import secrets
import threading
import uuid
from collections.abc import Iterable
from typing import Any, cast

from .clinical_context import atomic_evidence, evidence_catalog, filter_at_time, rank_evidence, time_key
from .schemas import (
    AtomicCasePhase,
    CaseBrief,
    EvidenceItem,
    EvidenceQuery,
    EvidenceRequest,
    PhaseDetectionResult,
)

build_deterministic_evidence: Any
compact_evidence_for_prompt: Any
try:
    from .evidence_extractor import (
        build_deterministic_evidence as _build_deterministic_evidence,
        compact_evidence_for_prompt as _compact_evidence_for_prompt,
    )

    build_deterministic_evidence = _build_deterministic_evidence
    compact_evidence_for_prompt = _compact_evidence_for_prompt
except Exception:  # pragma: no cover
    build_deterministic_evidence = None
    compact_evidence_for_prompt = None


TYPE_HINTS = {
    "labs": ("lab", "labs", "exam", "test", "ogtt", "hba1c", "glucose", "protein"),
    "vitals": ("vital", "vitals", "bloodPressure", "bp", "blood pressure", "heart rate"),
    "ultrasound": ("ultrasound", "bpd", "hc", "ac", "fl", "placenta", "umbilical", "s/d"),
    "mri": ("mri", "dicom"),
    "genetics": ("nipt", "nipt-plus", "cma", "cnv", "wes", "vcf", "clinvar", "hpo", "variant", "karyotype", "gene"),
    "ctg": ("ctg", "fhr", "toco"),
    "delivery": ("delivery", "labor", "cervical", "bleeding", "apgar"),
    "neonate": ("neonate", "newborn", "jaundice", "bilirubin", "asphyxia", "respiration"),
    "medication": ("drug", "medication", "lactation"),
    "postpartum": ("postpartum", "breastfeeding"),
}

SIGNAL_KEYWORDS = (
    "OGTT",
    "HbA1c",
    "glucose",
    "blood pressure",
    "SBP",
    "DBP",
    "proteinuria",
    "FGR",
    "BPD",
    "HC",
    "AC",
    "FL",
    "S/D",
    "PI",
    "NIPT",
    "CMA",
    "CTG",
    "FHR",
    "TOCO",
    "pH",
    "Apgar",
    "bleeding",
    "shock",
    "bilirubin",
    "jaundice",
    "asphyxia",
    "breastfeeding",
    "medication",
)

STRUCTURED_TYPE_BY_TOP_LEVEL = {
    "patient": "general",
    "pregnancy": "general",
    "vitals": "vitals",
    "labs": "labs",
    "time_series": "general",
    "ctg": "ctg",
    "drugs": "medication",
    "reports": "general",
    "screening": "genetics",
    "delivery": "delivery",
    "postpartum": "postpartum",
    "neonate": "neonate",
    "growth": "neonate",
    "measurements": "general",
    "text": "general",
}


def _text(value: Any, *, max_chars: int = 1000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text[:max_chars]


def _contains_any(text: str, needles: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _guess_type(path: str, value: Any) -> str:
    blob = f"{path} {_text(value, max_chars=500)}"
    for evidence_type, hints in TYPE_HINTS.items():
        if _contains_any(blob, hints):
            return evidence_type
    return "general"


def _keywords(value: Any) -> list[str]:
    text = _text(value, max_chars=6000)
    found = [keyword for keyword in SIGNAL_KEYWORDS if keyword.lower() in text.lower()]
    return list(dict.fromkeys(found))


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def _iter_chunks(value: Any, path: str = "case") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        if not value:
            return
        for key, item in value.items():
            if key in {"ground_truth", "labels", "label", "evaluation_hint", "expected_output"}:
                continue
            child_path = f"{path}.{key}"
            if isinstance(item, (dict, list)) and len(_text(item, max_chars=5000)) > 1200:
                yield from _iter_chunks(item, child_path)
            else:
                yield child_path, item
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            child_path = f"{path}[{index}]"
            if isinstance(item, (dict, list)) and len(_text(item, max_chars=5000)) > 1200:
                yield from _iter_chunks(item, child_path)
            else:
                yield child_path, item
        return
    yield path, value


ATOMIC_PHASE_ORDER: tuple[AtomicCasePhase, ...] = (
    "pregnancy",
    "intrapartum",
    "postpartum",
    "neonatal",
)

PHASE_TEXT_RULES: dict[AtomicCasePhase, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "pregnancy": (
        ("pregnancy.gestational_signal", ("gestational", "antenatal", "prenatal", "孕周", "孕期", "妊娠", "产前")),
        ("pregnancy.screening", ("nipt", "cma", "karyotype", "wes", "无创", "染色体", "羊水穿刺")),
    ),
    "intrapartum": (
        (
            "delivery.labor_signal",
            ("ctg", "fhr", "toco", "labor", "cervical dilation", "胎监", "胎心监护", "宫缩", "宫口", "产程"),
        ),
    ),
    "postpartum": (
        ("postpartum.recovery", ("postpartum", "post-partum", "产后恢复", "产褥")),
        ("postpartum.breastfeeding", ("breastfeeding", "lactation", "哺乳", "泌乳")),
        ("postpartum.hemorrhage", ("postpartum hemorrhage", "产后出血")),
    ),
    "neonatal": (
        ("neonate.apgar", ("apgar",)),
        ("neonate.bilirubin", ("bilirubin", "jaundice", "胆红素", "黄疸")),
        ("neonate.respiration", ("newborn", "neonate", "neonatal", "新生儿", "窒息")),
        ("neonate.feeding", ("newborn feeding", "neonatal feeding", "新生儿喂养")),
    ),
}


def _item_text(item: EvidenceItem) -> str:
    return " ".join(
        (
            item.source_path,
            item.evidence_type,
            item.summary,
            _text(item.content, max_chars=4000),
            " ".join(item.keywords),
        )
    ).lower()


def _refs_for_source(items: list[EvidenceItem], source_prefix: str) -> list[str]:
    return [item.evidence_id for item in items if item.source_path.startswith(source_prefix)]


def _has_neonatal_subject(item: EvidenceItem) -> bool:
    """Shared lab markers require an explicit neonatal subject or source."""
    if item.evidence_type == "neonate":
        return True
    sources = [item.source_path]
    if isinstance(item.content, dict):
        for key in ("source_ref", "source_refs", "source_table", "patient_type", "subject", "subject_type"):
            value = item.content.get(key)
            if value:
                sources.append(str(value))
    return any(term in " ".join(sources).lower() for term in ("neonat", "newborn", "新生儿"))


def detect_case_phase(
    structured: dict[str, Any],
    items: list[EvidenceItem],
) -> PhaseDetectionResult:
    detected: list[AtomicCasePhase] = []
    triggers: list[str] = []
    evidence_refs: list[str] = []

    def add(phase: AtomicCasePhase, trigger: str, refs: list[str] | None = None) -> None:
        if phase not in detected:
            detected.append(phase)
        if trigger not in triggers:
            triggers.append(trigger)
        for evidence_id in refs or []:
            if evidence_id not in evidence_refs:
                evidence_refs.append(evidence_id)

    direct_sections: tuple[tuple[str, AtomicCasePhase, str], ...] = (
        ("pregnancy", "pregnancy", "pregnancy.non_empty"),
        ("ctg", "intrapartum", "ctg.non_empty"),
        ("postpartum", "postpartum", "postpartum.non_empty"),
        ("neonate", "neonatal", "neonate.non_empty"),
    )
    for section, phase, trigger in direct_sections:
        if not _is_empty(structured.get(section)):
            add(phase, trigger, _refs_for_source(items, f"structured.{section}"))

    for item in items:
        item_text = _item_text(item)
        source = item.source_path.lower()
        if item.evidence_type == "ctg":
            add("intrapartum", "evidence.ctg", [item.evidence_id])
        if item.evidence_type == "postpartum":
            add("postpartum", "evidence.postpartum", [item.evidence_id])
        if item.evidence_type == "neonate":
            add("neonatal", "evidence.neonate", [item.evidence_id])
        if item.evidence_type == "genetics":
            add("pregnancy", "evidence.prenatal_genetics", [item.evidence_id])
        if item.evidence_type in {"ultrasound", "mri"} and not any(
            term in source for term in ("neonat", "newborn", "chest_xray")
        ):
            add("pregnancy", "evidence.prenatal_imaging", [item.evidence_id])

        for phase, rules in PHASE_TEXT_RULES.items():
            for trigger, terms in rules:
                if trigger == "neonate.bilirubin" and not _has_neonatal_subject(item):
                    continue
                if any(term in item_text for term in terms):
                    add(phase, trigger, [item.evidence_id])
                    break

    ordered_phases = [phase for phase in ATOMIC_PHASE_ORDER if phase in detected]
    if not ordered_phases:
        case_phase = "unclear"
    elif len(ordered_phases) == 1:
        case_phase = ordered_phases[0]
    else:
        case_phase = "mixed"
    return PhaseDetectionResult(
        case_phase=cast(Any, case_phase),
        detected_phases=ordered_phases,
        phase_triggers=triggers,
        phase_evidence_refs=evidence_refs,
    )


class CaseAccessDeniedError(PermissionError):
    """Raised when a caller lacks a valid per-case token or admin authorization."""


_FORBIDDEN_SNAPSHOT_KEYS = frozenset(
    {
        "ground_truth",
        "labels",
        "label",
        "labels_hidden",
        "target",
        "supervision",
        "label_value",
        "label_source",
        "reference_standard",
        "evaluation_hint",
        "expected_output",
    }
)


def _scrub_snapshot_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _scrub_snapshot_fields(v) for k, v in value.items() if k not in _FORBIDDEN_SNAPSHOT_KEYS}
    if isinstance(value, list):
        return [_scrub_snapshot_fields(item) for item in value]
    return copy.deepcopy(value)


class EvidenceStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._raw_cases: dict[str, dict[str, Any]] = {}
        self._filtered_cases: dict[str, dict[str, Any]] = {}
        self._structured_cases: dict[str, dict[str, Any]] = {}
        self._briefs: dict[str, CaseBrief] = {}
        self._items: dict[str, list[EvidenceItem]] = {}
        self._clinical_items: dict[str, list[EvidenceItem]] = {}
        self._evidence_requests: dict[str, list[EvidenceRequest]] = {}
        self._case_tokens: dict[str, str] = {}

    def _assert_authorized_locked(self, case_id: str, *, case_token: str | None, is_admin: bool) -> None:
        if is_admin:
            return
        expected = self._case_tokens.get(case_id)
        if not expected or not case_token or not hmac.compare_digest(expected, case_token.strip()):
            raise CaseAccessDeniedError(f"access denied for case: {case_id}")

    def has_case(self, case_id: str) -> bool:
        with self._lock:
            return case_id in self._briefs

    def get_case_token(self, case_id: str) -> str | None:
        with self._lock:
            return self._case_tokens.get(case_id)

    def verify_case_token(self, case_id: str, token: str | None) -> bool:
        with self._lock:
            expected = self._case_tokens.get(case_id)
        if not expected or not token:
            return False
        return hmac.compare_digest(expected, token.strip())

    def get_filtered_case_data(self, case_id: str) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._filtered_cases.get(case_id, {}))

    def create_case_atomic(
        self,
        case_data: dict[str, Any],
        *,
        case_id: str | None = None,
        user_request: str = "",
        allow_overwrite: bool = False,
    ) -> tuple[CaseBrief, str]:
        """Atomically check existence, ingest case data, and mint a per-case access token."""
        with self._lock:
            resolved_id = str(case_id).strip() if case_id and str(case_id).strip() else f"case_{uuid.uuid4().hex}"
            if not allow_overwrite and resolved_id in self._briefs:
                raise FileExistsError(f"case already exists: {resolved_id}")
            brief = self.add_case(case_data, case_id=resolved_id, user_request=user_request)
            token = self._case_tokens[brief.case_id]
            return brief, token

    def authorize_and_create_or_replace_case(
        self,
        case_data: dict[str, Any],
        *,
        case_id: str | None = None,
        user_request: str = "",
        case_token: str | None = None,
        is_admin: bool = False,
    ) -> tuple[CaseBrief, str]:
        """Atomically verify authorization (if replacing) and create/replace a case under self._lock."""
        with self._lock:
            resolved_id = str(case_id).strip() if case_id and str(case_id).strip() else f"case_{uuid.uuid4().hex}"
            if resolved_id in self._briefs:
                self._assert_authorized_locked(resolved_id, case_token=case_token, is_admin=is_admin)
            brief = self.add_case(case_data, case_id=resolved_id, user_request=user_request)
            token = self._case_tokens[brief.case_id]
            return brief, token

    def authorize_and_get_brief(
        self, case_id: str, *, case_token: str | None = None, is_admin: bool = False
    ) -> CaseBrief:
        with self._lock:
            self._assert_authorized_locked(case_id, case_token=case_token, is_admin=is_admin)
            return self.get_brief(case_id)

    def authorize_and_query(
        self, query: EvidenceQuery, *, case_token: str | None = None, is_admin: bool = False
    ) -> list[EvidenceItem]:
        with self._lock:
            self._assert_authorized_locked(query.case_id, case_token=case_token, is_admin=is_admin)
            return self.query(query)

    def authorize_and_get_item(
        self, case_id: str, evidence_id: str, *, case_token: str | None = None, is_admin: bool = False
    ) -> EvidenceItem:
        with self._lock:
            self._assert_authorized_locked(case_id, case_token=case_token, is_admin=is_admin)
            return self.get_item(case_id, evidence_id)

    def authorize_and_add_request(
        self, case_id: str, request: EvidenceRequest, *, case_token: str | None = None, is_admin: bool = False
    ) -> EvidenceRequest:
        with self._lock:
            self._assert_authorized_locked(case_id, case_token=case_token, is_admin=is_admin)
            return self.add_evidence_request(case_id, request)

    def authorize_and_list_requests(
        self, case_id: str, *, status: str | None = None, case_token: str | None = None, is_admin: bool = False
    ) -> list[EvidenceRequest]:
        with self._lock:
            self._assert_authorized_locked(case_id, case_token=case_token, is_admin=is_admin)
            return self.list_evidence_requests(case_id, status=status)

    def authorize_and_update_request(
        self,
        case_id: str,
        request_id: str,
        status: str,
        *,
        evidence_refs: list[str] | None = None,
        case_token: str | None = None,
        is_admin: bool = False,
    ) -> EvidenceRequest:
        with self._lock:
            self._assert_authorized_locked(case_id, case_token=case_token, is_admin=is_admin)
            return self.update_evidence_request_status(case_id, request_id, status, evidence_refs=evidence_refs)

    def add_case(
        self,
        case_data: dict[str, Any],
        *,
        case_id: str | None = None,
        user_request: str = "",
    ) -> CaseBrief:
        if not isinstance(case_data, dict):
            raise TypeError("case_data must be a JSON object")
        raw_payload = case_data
        if isinstance(case_data.get("userData"), dict):
            outer_meta = {k: v for k, v in case_data.items() if k != "userData"}
            inner = dict(case_data["userData"])
            if isinstance(outer_meta.get("prediction_inputs"), dict) and isinstance(
                inner.get("prediction_inputs"), dict
            ):
                inner["prediction_inputs"] = {**outer_meta["prediction_inputs"], **inner["prediction_inputs"]}
            case_data = {**outer_meta, **inner}
        case_id = str(case_id).strip() if case_id and str(case_id).strip() else f"case_{uuid.uuid4().hex}"
        from .prediction_tools import binding_items

        prediction_bindings = case_data.get("prediction_inputs", {})
        case_data = {k: v for k, v in case_data.items() if k != "prediction_inputs"}
        decision_time = str(case_data.get("decision_time") or case_data.get("history_end_time") or "")
        temporal_stats: dict[str, Any] = {}
        if decision_time and time_key(decision_time) != float("-inf"):
            case_data = filter_at_time(case_data, decision_time, stats=temporal_stats, container_only=True)
            if isinstance(prediction_bindings, dict) and prediction_bindings:
                prediction_bindings = filter_at_time(
                    prediction_bindings, decision_time, stats=temporal_stats, container_only=True
                )
        filtered_snapshot = _scrub_snapshot_fields(case_data)
        if isinstance(prediction_bindings, dict) and prediction_bindings:
            filtered_snapshot["prediction_inputs"] = _scrub_snapshot_fields(prediction_bindings)
        structured = self._build_structured_evidence(case_data)
        items = self._build_items(case_data, structured)
        clinical_items, preparation = atomic_evidence(items, decision_time=decision_time)
        preparation["future_records_excluded"] += temporal_stats.get("future_records_excluded", 0)
        brief = self._build_brief(case_id, case_data, clinical_items, user_request=user_request, structured=structured)
        brief.decision_time = decision_time
        brief.preprocessing_metadata = preparation
        brief.evidence_catalog = evidence_catalog(clinical_items)
        prediction_evidence = binding_items(prediction_bindings)
        items.extend(prediction_evidence)
        clinical_items.extend(prediction_evidence)
        brief.available_prediction_tasks = list(prediction_bindings)
        brief.evidence_index.extend(
            {"evidence_id": e.evidence_id, "evidence_type": e.evidence_type, "summary": e.summary}
            for e in prediction_evidence
        )
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._raw_cases[case_id] = raw_payload
            self._filtered_cases[case_id] = filtered_snapshot
            self._structured_cases[case_id] = structured
            self._items[case_id] = items
            self._clinical_items[case_id] = clinical_items
            self._briefs[case_id] = brief
            self._evidence_requests[case_id] = []
            self._case_tokens[case_id] = token
        return brief

    def get_brief(self, case_id: str) -> CaseBrief:
        return self._briefs[case_id]

    def get_item(self, case_id: str, evidence_id: str) -> EvidenceItem:
        for item in self._clinical_items.get(case_id, []) + self._items.get(case_id, []):
            if item.evidence_id == evidence_id:
                return item
        raise KeyError(f"evidence item not found: {case_id}/{evidence_id}")

    def get_structured_evidence(self, case_id: str) -> dict[str, Any]:
        return self._structured_cases.get(case_id, {})

    def add_evidence_request(self, case_id: str, request: EvidenceRequest) -> EvidenceRequest:
        request = request.model_copy(update={"case_id": case_id or request.case_id})
        requests = self._evidence_requests.setdefault(case_id, [])
        if any(item.request_id == request.request_id for item in requests):
            suffix = len(requests) + 1
            request = request.model_copy(update={"request_id": f"{request.request_id}_{suffix:03d}"})
        requests.append(request)
        return request

    def add_evidence_requests(self, case_id: str, requests: list[EvidenceRequest]) -> list[EvidenceRequest]:
        return [self.add_evidence_request(case_id, request) for request in requests]

    def list_evidence_requests(
        self,
        case_id: str,
        *,
        status: str | None = None,
    ) -> list[EvidenceRequest]:
        requests = list(self._evidence_requests.get(case_id, []))
        if status:
            requests = [request for request in requests if request.status == status]
        return requests

    def update_evidence_request_status(
        self,
        case_id: str,
        request_id: str,
        status: str,
        *,
        evidence_refs: list[str] | None = None,
    ) -> EvidenceRequest:
        if status not in {"pending", "fulfilled", "waived", "unavailable"}:
            raise ValueError(f"invalid evidence request status: {status}")
        requests = self._evidence_requests.get(case_id, [])
        for index, request in enumerate(requests):
            if request.request_id != request_id:
                continue
            updated = request.model_copy(
                update={
                    "status": status,
                    "evidence_refs": evidence_refs if evidence_refs is not None else request.evidence_refs,
                }
            )
            requests[index] = updated
            return updated
        raise KeyError(f"evidence request not found: {case_id}/{request_id}")

    def query(self, query: EvidenceQuery) -> list[EvidenceItem]:
        items = list(self._clinical_items.get(query.case_id, self._items.get(query.case_id, [])))
        if query.refs:
            ref_set = set(query.refs)
            items += [
                item
                for item in self._items.get(query.case_id, [])
                if item.evidence_id in ref_set and item.evidence_id not in {i.evidence_id for i in items}
            ]
            if not query.include_related:
                items = [item for item in items if item.evidence_id in ref_set]
        if query.evidence_types:
            type_set = set(query.evidence_types)
            items = [item for item in items if item.evidence_type in type_set or item.evidence_id in query.refs]
        if query.subject:
            items = [i for i in items if i.subject == query.subject]
        if query.subjects:
            items = [i for i in items if i.subject in query.subjects or i.evidence_id in query.refs]
        if query.start_time:
            items = [i for i in items if time_key(i.observed_at) >= time_key(query.start_time)]
        if query.end_time:
            items = [i for i in items if i.observed_at and time_key(i.observed_at) <= time_key(query.end_time)]
        return rank_evidence(items, query.keywords, query.refs)[: query.max_items]

    def slice_for_department(
        self,
        case_id: str,
        *,
        evidence_types: list[str] | None = None,
        keywords: list[str] | None = None,
        max_items: int = 20,
    ) -> list[EvidenceItem]:
        return self.query(
            EvidenceQuery(
                case_id=case_id,
                evidence_types=evidence_types or [],
                keywords=keywords or [],
                max_items=max_items,
                reason="department evidence slice",
            )
        )

    def slice_for_tool(
        self,
        case_id: str,
        task_name: str,
        *,
        max_items: int = 20,
    ) -> list[EvidenceItem]:
        spec = TOOL_EVIDENCE_SOURCE_HINTS.get(task_name, {})
        # Parameter mapping must see the original nested records and full arrays.
        items = list(self._items.get(case_id, []))
        types = set(spec.get("evidence_types") or [])
        if types:
            items = [i for i in items if i.evidence_type in types]
        decision_time = self._briefs[case_id].decision_time
        if decision_time and time_key(decision_time) != float("-inf"):
            filtered_items = []
            for item in items:
                content = filter_at_time(item.content, decision_time)
                if not _is_empty(content):
                    filtered_items.append(item.model_copy(update={"content": content}))
            items = filtered_items
        return rank_evidence(items, list(spec.get("keywords") or []))[:max_items]

    def _build_structured_evidence(self, case_data: dict[str, Any]) -> dict[str, Any]:
        if build_deterministic_evidence is None:
            return {}
        try:
            structured = build_deterministic_evidence(case_data)
        except Exception:
            return {}
        return structured if isinstance(structured, dict) else {}

    def _build_items(self, case_data: dict[str, Any], structured: dict[str, Any]) -> list[EvidenceItem]:
        if structured:
            structured_items = self._build_structured_items(structured)
            if structured_items:
                return structured_items + self._build_raw_supplement_items(case_data, structured_items)

        items: list[EvidenceItem] = []
        counters: dict[str, int] = {}
        for path, value in _iter_chunks(case_data):
            evidence_type = _guess_type(path, value)
            counters[evidence_type] = counters.get(evidence_type, 0) + 1
            evidence_id = f"{evidence_type}_{counters[evidence_type]:03d}"
            items.append(
                EvidenceItem(
                    evidence_id=evidence_id,
                    evidence_type=evidence_type,
                    summary=_text(value, max_chars=300),
                    content=value,
                    source_path=path,
                    keywords=_keywords(value),
                )
            )
        return items

    def _build_raw_supplement_items(
        self,
        case_data: dict[str, Any],
        existing_items: list[EvidenceItem],
    ) -> list[EvidenceItem]:
        existing_paths = {item.source_path for item in existing_items}
        counters: dict[str, int] = {}
        for item in existing_items:
            match = re.match(r"([a-z_]+)_\d+$", item.evidence_id)
            if match:
                counters[match.group(1)] = max(
                    counters.get(match.group(1), 0), int(item.evidence_id.rsplit("_", 1)[-1])
                )

        raw_sections = {
            "patient": "general",
            "momMedicationInfo": "medication",
            "medical_history_text": "general",
            "momDiagnosisInfo": "general",
            "medications": "medication",
            "ctg": "ctg",
            "image_refs": "ctg",
            "images": "general",
            "time_series": "general",
            "vitals": "vitals",
            "labs": "labs",
            "nutrition": "general",
            "ultrasound": "ultrasound",
            "delivery": "delivery",
            "neonate": "neonate",
            "food_image_url": "general",
            "chest_xray_image_url": "general",
            "ultrasound_montage_image_url": "ultrasound",
            "growth": "neonate",
            "laborDecisionNursing": "delivery",
            "laborDecisionCesareanBp": "vitals",
            "momDetectionRecord": "vitals",
            "newbornFamilyLabTest": "labs",
            "intrauterineUltrasound": "ultrasound",
            "prenatalImaging": "ultrasound",
            "newbornFamilyUltrasound": "ultrasound",
        }
        items: list[EvidenceItem] = []
        for key, evidence_type in raw_sections.items():
            value = case_data.get(key)
            if _is_empty(value):
                continue
            source_path = f"raw.{key}"
            if source_path in existing_paths:
                continue
            counters[evidence_type] = counters.get(evidence_type, 0) + 1
            items.append(
                EvidenceItem(
                    evidence_id=f"{evidence_type}_{counters[evidence_type]:03d}",
                    evidence_type=evidence_type,
                    summary=_text(_compact_for_prompt(value), max_chars=500),
                    content=value,
                    source_path=source_path,
                    keywords=_keywords(value),
                )
            )
        prior_items = case_data.get("prior_evidence_items")
        if isinstance(prior_items, list):
            for idx, entry in enumerate(prior_items):
                if not isinstance(entry, dict):
                    continue
                ev_type = str(entry.get("evidence_type") or "general")
                counters[ev_type] = counters.get(ev_type, 0) + 1
                ev_id = str(entry.get("evidence_id") or f"{ev_type}_{counters[ev_type]:03d}")
                if any(existing.evidence_id == ev_id for existing in existing_items + items):
                    ev_id = f"prior_{ev_type}_{counters[ev_type]:03d}"
                content = entry.get("content") if entry.get("content") is not None else entry
                summary = str(entry.get("summary") or _text(_compact_for_prompt(content), max_chars=500))
                items.append(
                    EvidenceItem(
                        evidence_id=ev_id,
                        evidence_type=ev_type,
                        summary=summary,
                        content=content,
                        source_path=f"prior_evidence_items[{idx}]",
                        keywords=_keywords(content),
                    )
                )
        return items

    def _build_structured_items(self, structured: dict[str, Any]) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        counters: dict[str, int] = {}
        for path, value, evidence_type in _iter_structured_chunks(structured):
            counters[evidence_type] = counters.get(evidence_type, 0) + 1
            evidence_id = f"{evidence_type}_{counters[evidence_type]:03d}"
            items.append(
                EvidenceItem(
                    evidence_id=evidence_id,
                    evidence_type=evidence_type,
                    summary=_text(_compact_for_prompt(value), max_chars=500),
                    content=value,
                    source_path=f"structured.{path}",
                    keywords=_keywords(value),
                )
            )
        return items

    def _build_brief(
        self,
        case_id: str,
        case_data: dict[str, Any],
        items: list[EvidenceItem],
        *,
        user_request: str,
        structured: dict[str, Any],
    ) -> CaseBrief:
        has_cutoff = bool(case_data.get("decision_time") or case_data.get("history_end_time"))
        phase_detection = detect_case_phase({} if has_cutoff else structured, items)
        selected = rank_evidence(items, [user_request])[:24]
        selected_ids = {item.evidence_id for item in selected}
        key_signals = list(dict.fromkeys(keyword for item in items for keyword in item.keywords))
        available_types = sorted({item.evidence_type for item in items})
        return CaseBrief(
            case_id=case_id,
            patient_profile=_patient_profile(case_data, structured),
            user_request=user_request,
            chief_concern=_chief_concern(case_data, structured, user_request),
            case_phase=phase_detection.case_phase,
            detected_phases=phase_detection.detected_phases,
            phase_triggers=phase_detection.phase_triggers,
            phase_evidence_refs=[ref for ref in phase_detection.phase_evidence_refs if ref in selected_ids],
            key_signals=key_signals[:30],
            available_evidence_types=available_types,
            evidence_index=[
                {
                    "evidence_id": item.evidence_id,
                    "evidence_type": item.evidence_type,
                    "summary": item.summary,
                    "keywords": item.keywords,
                    "source_path": item.source_path,
                }
                for item in selected
            ],
            key_findings=[
                {
                    "evidence_id": item.evidence_id,
                    "subject": item.subject,
                    "observed_at": item.observed_at,
                    "abnormal": item.abnormal,
                    "summary": item.summary,
                }
                for item in selected[:8]
            ],
            current_treatments=[
                {
                    "evidence_id": item.evidence_id,
                    "summary": item.summary,
                    "observed_at": item.observed_at,
                    "active_status": "not_verified",
                }
                for item in rank_evidence([i for i in items if i.evidence_type == "medication"])[:6]
            ],
            missing_information=[str(i) for i in structured.get("missing_or_uncertain", [])[:12]],
        )


def _compact_for_prompt(value: Any) -> Any:
    if compact_evidence_for_prompt is None:
        return value
    try:
        return compact_evidence_for_prompt(value)
    except Exception:
        return value


def _iter_structured_chunks(structured: dict[str, Any]) -> Iterable[tuple[str, Any, str]]:
    for top_level, value in structured.items():
        if _is_empty(value) or top_level in {"source_paths", "missing_or_uncertain"}:
            continue
        if top_level == "images" and isinstance(value, dict):
            for image_key, image_value in value.items():
                if not _is_empty(image_value):
                    yield f"images.{image_key}", image_value, _image_evidence_type(str(image_key))
            continue
        if top_level == "reports" and isinstance(value, dict):
            for report_key, report_value in value.items():
                if not _is_empty(report_value):
                    yield f"reports.{report_key}", report_value, _report_evidence_type(str(report_key))
            continue
        yield str(top_level), value, STRUCTURED_TYPE_BY_TOP_LEVEL.get(str(top_level), "general")


def _image_evidence_type(image_key: str) -> str:
    lowered = image_key.lower()
    if "mri" in lowered:
        return "mri"
    if "fundus" in lowered:
        return "ultrasound"
    if "ultrasound" in lowered or "cervical" in lowered:
        return "ultrasound"
    return "general"


def _report_evidence_type(report_key: str) -> str:
    lowered = report_key.lower()
    if any(term in lowered for term in ("genetic", "nipt", "cma", "cnv", "wes", "vcf", "variant")):
        return "genetics"
    if "mri" in lowered:
        return "mri"
    if "ultrasound" in lowered:
        return "ultrasound"
    if "lab" in lowered:
        return "labs"
    return "general"


def _patient_profile(case_data: dict[str, Any], structured: dict[str, Any]) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for source in (
        structured.get("patient"),
        structured.get("pregnancy"),
        case_data.get("patient"),
        case_data.get("pregnancy"),
        case_data.get("momPatientInfo"),
        case_data,
    ):
        if not isinstance(source, dict):
            continue
        for key in (
            "patient_id",
            "medicalRecordNo",
            "medical_record_no",
            "age",
            "sex",
            "gestational_age_weeks",
            "gestational_weeks",
            "gestational_age",
            "gravida",
            "gravidity",
            "para",
            "parity",
            "birth_weight",
            "country",
        ):
            value = source.get(key)
            if value not in (None, "", [], {}):
                profile[key] = value
    return profile


def _chief_concern(case_data: dict[str, Any], structured: dict[str, Any], user_request: str) -> str:
    text = structured.get("text") if isinstance(structured.get("text"), dict) else {}
    candidates = [
        case_data.get("chief_concern"),
        case_data.get("主诉"),
        text.get("chief_complaint") if isinstance(text, dict) else None,
        text.get("admissionPrimaryDiagnosis") if isinstance(text, dict) else None,
        user_request,
    ]
    for candidate in candidates:
        if candidate not in (None, "", [], {}):
            return str(candidate)[:500]
    return ""


class EvidenceProcessor(EvidenceStore):
    """EvidenceStore with an explicit name for the processing/query layer."""


TOOL_EVIDENCE_SOURCE_HINTS: dict[str, dict[str, list[str]]] = {
    "estimate_food_nutrition_from_image": {"evidence_types": ["general"], "keywords": ["food", "meal", "nutrition"]},
    "classify_fetal_ultrasound_image": {"evidence_types": ["ultrasound"], "keywords": ["ultrasound", "DICOM"]},
    "localize_fetal_region_ellipse": {
        "evidence_types": ["ultrasound"],
        "keywords": ["ultrasound", "fetal", "ellipse", "segmentation", "胎儿", "椭圆"],
    },
    "classify_fetal_ultrasound_plane": {"evidence_types": ["ultrasound"], "keywords": ["ultrasound", "DICOM"]},
    "measure_fetal_head_circumference": {
        "evidence_types": ["ultrasound"],
        "keywords": ["ultrasound", "HC", "head circumference"],
    },
    "analyze_placenta_mri_phenotype": {"evidence_types": ["mri"], "keywords": ["MRI", "DICOM", "placenta"]},
    "classify_cervical_image_type": {"evidence_types": ["ultrasound"], "keywords": ["cervical", "ultrasound"]},
    "predict_fundus_multilabel_conditions": {"evidence_types": ["ultrasound", "general"], "keywords": ["fundus"]},
    "generate_ultrasound_report": {"evidence_types": ["ultrasound"], "keywords": ["ultrasound", "DICOM", "montage"]},
    "amniotic_fluid_volume": {
        "evidence_types": ["ultrasound"],
        "keywords": ["ultrasound", "montage", "amniotic", "羊水"],
    },
    "umbilical_cord_abnormality": {
        "evidence_types": ["ultrasound"],
        "keywords": ["ultrasound", "montage", "umbilical", "脐带"],
    },
    "postpartum_hemorrhage_risk": {
        "evidence_types": ["ultrasound"],
        "keywords": ["ultrasound", "montage", "hemorrhage", "出血"],
    },
    "classify_chest_xray_image": {
        "evidence_types": ["neonate", "general"],
        "keywords": ["chest", "xray", "pneumonia", "respiration"],
    },
    "task2_1_gdm_ogtt_eval": {"evidence_types": ["labs", "general"], "keywords": ["OGTT", "glucose", "HbA1c"]},
    "time_series_task2": {"evidence_types": ["labs", "general"], "keywords": ["glucose", "insulin", "sequence"]},
    "task5_1_lactation_drug_safety": {
        "evidence_types": ["medication", "general", "neonate"],
        "keywords": ["drug", "medication", "lactation"],
    },
    "task8_2_lactation_risk_level": {
        "evidence_types": ["medication", "general", "neonate"],
        "keywords": ["drug", "medication", "lactation"],
    },
    "genetic_wes_risk": {
        "evidence_types": ["genetics", "general"],
        "keywords": ["WES", "VCF", "ClinVar", "HPO", "variant", "candidate"],
    },
    "genetic_nipt_risk": {
        "evidence_types": ["genetics", "general"],
        "keywords": ["NIPT", "NIPT-PLUS", "fetal fraction", "T21", "T18", "T13"],
    },
    "genetic_cnv_risk": {
        "evidence_types": ["genetics", "general"],
        "keywords": ["CMA", "CNV", "Array", "copy number", "deletion", "duplication"],
    },
    "task25_1_interpret_excel_lab_report": {"evidence_types": ["labs"], "keywords": ["lab", "test"]},
    "task3_1_immune_infection_label": {
        "evidence_types": ["labs", "general"],
        "keywords": ["infection", "immune", "TORCH", "CRP", "antibody"],
    },
    "task4_1_maternal_thrombosis_risk": {
        "evidence_types": ["labs", "delivery", "general"],
        "keywords": ["thrombosis", "D-Dimer", "coagulation"],
    },
    "task8_1_neonatal_feeding_labels": {
        "evidence_types": ["neonate", "delivery", "medication"],
        "keywords": ["newborn", "feeding", "breastfeeding", "Apgar"],
    },
    "task8_1_lactation_labels": {
        "evidence_types": ["neonate", "postpartum", "medication"],
        "keywords": ["lactation", "breastfeeding", "milk", "feeding"],
    },
    "task8_1_preterm_gut_labels": {
        "evidence_types": ["neonate", "postpartum"],
        "keywords": ["preterm", "premature", "gut", "microbiota", "feeding"],
    },
    "task20_1_pph_classification": {
        "evidence_types": ["delivery", "vitals", "labs"],
        "keywords": ["postpartum hemorrhage", "bleeding", "PPH", "shock"],
    },
    "time_series_task7": {"evidence_types": ["delivery"], "keywords": ["cervical", "labor", "delivery"]},
    "time_series_task8": {"evidence_types": ["delivery", "vitals"], "keywords": ["bleeding", "PPH"]},
    "time_series_task9": {"evidence_types": ["ctg", "delivery"], "keywords": ["CTG", "FHR", "TOCO", "Apgar"]},
    "time_series_task10": {
        "evidence_types": ["vitals", "delivery", "neonate"],
        "keywords": ["Apgar", "asphyxia", "birth_weight", "vital"],
    },
    "time_series_task11": {"evidence_types": ["labs", "neonate"], "keywords": ["bilirubin", "TBIL", "jaundice"]},
    "time_series_task12": {
        "evidence_types": ["neonate"],
        "keywords": ["weight", "height", "head_circumference", "growth", "age_days"],
    },
    "time_series_task1": {
        "evidence_types": ["vitals"],
        "keywords": ["blood pressure", "SBP", "DBP", "antihypertensive"],
    },
    "time_series_task3": {
        "evidence_types": ["ultrasound", "general"],
        "keywords": ["BPD", "HC", "AC", "FL", "fetal growth", "FGR"],
    },
    "time_series_task4": {"evidence_types": ["ultrasound", "general"], "keywords": ["umbilical", "S/D", "PI", "RI"]},
    "time_series_task5": {"evidence_types": ["ctg"], "keywords": ["CTG", "FHR", "TOCO"]},
    "time_series_task6": {"evidence_types": ["ctg"], "keywords": ["CTG", "FHR", "TOCO", "acidosis", "pH"]},
}
GLOBAL_EVIDENCE_STORE = EvidenceProcessor()
