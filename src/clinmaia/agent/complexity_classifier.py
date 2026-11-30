from __future__ import annotations

import json
from typing import Any

from .schemas import CaseBrief
from .state import ComplexityLevel, ComplexityState, utc_now_iso

CRITICAL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ctg_late_deceleration", ("late deceleration", "\u665a\u671f\u51cf\u901f")),
    ("fetal_distress", ("fetal distress", "\u80ce\u513f\u7a98\u8feb", "\u80ce\u5fc3\u5f02\u5e38")),
    (
        "shock_or_massive_bleeding",
        ("shock", "\u4f11\u514b", "massive bleeding", "\u5927\u51fa\u8840", "\u51fa\u8840\u4f11\u514b"),
    ),
    ("acidosis", ("acidosis", "\u9178\u4e2d\u6bd2")),
    (
        "eclampsia_or_severe_preeclampsia",
        ("eclampsia", "\u5b50\u75eb", "severe preeclampsia", "\u91cd\u5ea6\u5b50\u75eb\u524d\u671f"),
    ),
    (
        "placental_abruption_or_rupture",
        ("placental abruption", "\u80ce\u76d8\u65e9\u5265", "uterine rupture", "\u5b50\u5bab\u7834\u88c2"),
    ),
    ("decreased_fetal_movement", ("decreased fetal movement", "\u80ce\u52a8\u51cf\u5c11")),
)

HIGH_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gestational_diabetes", ("gdm", "gestational diabetes", "\u598a\u5a20\u671f\u7cd6\u5c3f\u75c5")),
    ("hypertension", ("hypertension", "preeclampsia", "\u9ad8\u8840\u538b", "\u5b50\u75eb\u524d\u671f")),
    ("thrombosis", ("thrombosis", "d-dimer", "d dimer", "\u8840\u6813", "d-\u4e8c\u805a\u4f53", "\u6613\u6813\u75c7")),
    ("scarred_uterus", ("scarred uterus", "previous cesarean", "\u7622\u75d5\u5b50\u5bab", "\u5256\u5bab\u4ea7\u53f2")),
    (
        "fetal_growth_or_umbilical_flow",
        ("fgr", "growth restriction", "\u80ce\u513f\u751f\u957f\u53d7\u9650", "\u8110\u52a8\u8109"),
    ),
    ("preterm_or_pprom", ("preterm", "pprom", "\u65e9\u4ea7", "\u80ce\u819c\u65e9\u7834")),
    ("infection_or_autoimmune", ("infection", "autoimmune", "\u611f\u67d3", "\u514d\u75ab")),
)

MODERATE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("anemia", ("anemia", "hemoglobin", "\u8d2b\u8840", "\u8840\u7ea2\u86cb\u767d")),
    ("abnormal_ultrasound", ("ultrasound", "mri", "\u8d85\u58f0", "\u6838\u78c1", "\u80ce\u76d8")),
    ("neonatal_risk", ("neonate", "apgar", "jaundice", "\u65b0\u751f\u513f", "\u9ec4\u75b8", "\u7a92\u606f")),
)


def _compact_text(*values: Any) -> str:
    parts: list[str] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            parts.append(value)
        else:
            try:
                parts.append(json.dumps(value, ensure_ascii=False, default=str))
            except Exception:
                parts.append(str(value))
    return "\n".join(parts).lower()


def _matched_rules(text: str, rules: tuple[tuple[str, tuple[str, ...]], ...]) -> list[str]:
    hits: list[str] = []
    for rule_id, terms in rules:
        if any(term.lower() in text for term in terms):
            hits.append(rule_id)
    return hits


def classify_case_complexity(
    *,
    case_brief: CaseBrief | None,
    case_data: dict[str, Any] | None = None,
    user_request: str = "",
) -> ComplexityState:
    text = _compact_text(
        user_request,
        case_brief.model_dump() if case_brief else None,
        case_data or {},
    )
    if not text.strip():
        return ComplexityState(
            level="unknown",
            rationale="No case text was available for complexity classification.",
            classified_at=utc_now_iso(),
        )

    critical_hits = _matched_rules(text, CRITICAL_RULES)
    high_hits = _matched_rules(text, HIGH_RULES)
    moderate_hits = _matched_rules(text, MODERATE_RULES)
    triggers = list(dict.fromkeys(critical_hits + high_hits + moderate_hits))

    level: ComplexityLevel
    if critical_hits:
        level = "critical"
    elif len(high_hits) >= 2:
        level = "high"
    elif high_hits or moderate_hits:
        level = "moderate"
    else:
        level = "low"

    return ComplexityState(
        level=level,
        triggers=triggers,
        rationale=(
            f"Rule-based phase-1 classifier assigned {level}; "
            f"critical={len(critical_hits)}, high={len(high_hits)}, moderate={len(moderate_hits)}."
        ),
        classified_at=utc_now_iso(),
    )
