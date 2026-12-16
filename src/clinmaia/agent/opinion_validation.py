"""Validate business schema separately from JSON syntax, with reversible repairs."""

from copy import deepcopy

from pydantic import ValidationError

from .schemas import DepartmentOpinion


def validate_coordinator(value, fallback, *, require_final=False):
    from .schemas import CoordinatorOutput

    audit = {
        "stage": "coordinator.schema",
        "original": deepcopy(value),
        "status": "valid",
        "repairs": [],
        "errors": [],
        "fallback_used": False,
    }
    candidate = deepcopy(value)
    if candidate == fallback.model_dump():
        result = fallback.model_copy(deep=True)
        audit.update(status="upstream_fallback", fallback_used=True)
    else:
        if isinstance(candidate, dict) and "final_summary" not in candidate and "answer_to_user_request" in candidate:
            candidate = {"stop": True, "final_summary": candidate}
            audit["repairs"].append("flat_final_summary_to_wrapper")
        final_summary_obj = candidate.get("final_summary") if isinstance(candidate, dict) else None
        missing_final = require_final and (
            not isinstance(final_summary_obj, dict)
            or not isinstance(final_summary_obj.get("answer_to_user_request"), str)
            or not final_summary_obj["answer_to_user_request"].strip()
        )
        missing_review = (
            not require_final
            and isinstance(candidate, dict)
            and not any(key in candidate for key in ("stop", "next_actions", "final_summary"))
        )
        if missing_final or missing_review:
            result = fallback.model_copy(deep=True)
            audit.update(
                status="schema_error",
                fallback_used=True,
                errors=[
                    {
                        "loc": ["final_summary", "answer_to_user_request"] if require_final else [],
                        "type": "missing_required_output",
                        "msg": "Required model decision or final answer is missing",
                    }
                ],
            )
            result.output_validation = audit
            return result
        try:
            result = CoordinatorOutput.model_validate(candidate)
            audit["status"] = "repaired" if audit["repairs"] else "valid"
        except ValidationError as exc:
            audit["errors"] = [
                {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
                for e in exc.errors(include_input=False, include_url=False)
            ]
            result = fallback.model_copy(deep=True)
            audit.update(status="schema_error", fallback_used=True)
    result.output_validation = audit
    return result


def validate_opinion(value, fallback):
    original = deepcopy(value)
    audit = {
        "stage": "department.opinion_schema",
        "original": original,
        "repairs": [],
        "errors": [],
        "status": "valid",
        "fallback_used": False,
    }
    candidate = deepcopy(value)
    if isinstance(candidate, dict):
        # Metadata is assigned by the application, never trusted from the model.
        supplied_fallback = candidate.get("generation_status") == "fallback"
        candidate.pop("output_validation", None)
        answers = candidate.get("answers")
        if isinstance(answers, dict) and answers:
            if "answer" in answers and ("question_id" in answers or "question" in answers):
                candidate["answers"] = [answers]
                audit["repairs"].append("singleton_answer_to_list")
            elif all(isinstance(k, str) and k.startswith("Q") and k[1:].isdigit() for k in answers):
                converted = []
                for key, answer in answers.items():
                    if isinstance(answer, str):
                        converted.append({"question_id": key, "answer": answer})
                    elif isinstance(answer, dict) and answer.get("question_id", key) == key:
                        converted.append({"question_id": key, **answer})
                    else:
                        break
                else:
                    candidate["answers"] = converted
                    audit["repairs"].append("question_map_to_answer_list")
    else:
        supplied_fallback = False
    try:
        opinion = DepartmentOpinion.model_validate(candidate)
        if supplied_fallback:
            audit.update(status="upstream_fallback", fallback_used=True)
            opinion.generation_status = "fallback"
        else:
            opinion.generation_status = "model"
            audit["status"] = "repaired" if audit["repairs"] else "valid"
    except ValidationError as exc:
        audit["errors"] = [
            {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
            for e in exc.errors(include_input=False, include_url=False)
        ]
        audit.update(status="schema_error", fallback_used=True)
        opinion = fallback.model_copy(deep=True)
        opinion.generation_status = "fallback"
        opinion.quality_issues.append("opinion_schema_error")
    opinion.output_validation = audit
    return opinion


def validate_answer_coverage(opinion, questions):
    """Detect duplicate/unknown identities before any fallback completion occurs."""
    valid = {f"Q{i + 1}" for i in range(len(questions))}
    seen = set()
    errors = []
    identities = []
    rejected_identities = set()
    rejected_indices = set()
    for idx, answer in enumerate(opinion.answers):
        identity = answer.question_id or (
            f"Q{questions.index(answer.question) + 1}" if answer.question in questions else ""
        )
        identities.append(identity)
        if not identity or identity not in valid:
            errors.append({"loc": ["answers", answer.question_id], "type": "unknown_question"})
            rejected_indices.add(idx)
        elif identity in seen:
            errors.append({"loc": ["answers", identity], "type": "duplicate_question"})
            rejected_identities.add(identity)
        elif (
            answer.question and answer.question in questions and identity != f"Q{questions.index(answer.question) + 1}"
        ):
            errors.append({"loc": ["answers", identity], "type": "question_identity_mismatch"})
            rejected_identities.add(identity)
        if identity:
            seen.add(identity)
    if errors:
        opinion.answers = [
            answer
            for idx, (answer, identity) in enumerate(zip(opinion.answers, identities, strict=True))
            if idx not in rejected_indices and identity not in rejected_identities
        ]
        opinion.output_validation.setdefault("errors", []).extend(errors)
        opinion.output_validation.update(status="coverage_error", fallback_used=True)
        opinion.quality_issues.append("answer_identity_error")
        opinion.generation_status = "partial_fallback" if opinion.generation_status == "model" else "fallback"
    return opinion
