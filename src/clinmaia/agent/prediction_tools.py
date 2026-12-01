"""Seven explicitly versioned task predictors. Generic opinions never use LoRA."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import re
import time
from functools import lru_cache
from itertools import count
from pathlib import Path
from uuid import uuid4

import jsonschema

from .common.model_json import parse_model_json
from .schemas import EvidenceItem
from .state import ModelTaskResult

CONFIG = Path(__file__).resolve().parent / "config/prediction_tools.json"
FORBIDDEN = {"labels_hidden", "target", "supervision", "label_value", "label_source", "reference_standard"}
MAX_IMAGES_PER_REQUEST = 16
MODEL_IMAGE_SIZE = 768
_PREDICTION_ENDPOINT_COUNTER = count()

LEGACY_TASK_ALIASES: dict[str, str] = {
    "M2-10": "M2-09",
    "M3-05": "M3-04",
    "predict_m2_10": "M2-09",
    "predict_m3_05": "M3-04",
}


@lru_cache(maxsize=1)
def specs():
    data = json.loads(CONFIG.read_text(encoding="utf-8"))["tasks"]
    return {x["task_id"]: x for x in data}


def task_id(name):
    canonical = LEGACY_TASK_ALIASES.get(str(name), str(name))
    return next(
        (k for k, v in specs().items() if canonical in {k, v["tool_name"], *(v.get("legacy_aliases") or ())}),
        None,
    )


def requested_prediction_plans(brief):
    from .schemas import DepartmentPlan

    plans = {}
    for task in brief.available_prediction_tasks:
        if not re.search(r"(?<![A-Za-z0-9-])" + re.escape(task) + r"(?![A-Za-z0-9-])", brief.user_request, re.I):
            continue
        spec = specs()[task]
        owner = spec["specialty_id"]
        if owner not in plans:
            plans[owner] = DepartmentPlan(
                agent_id=owner, priority="high", reason="用户明确请求已提供原生输入的预测任务"
            )
        plans[owner].clinical_questions.append("完成" + task + " " + spec["name"] + "，引用任务预测并说明依据与限制。")
        plans[owner].evidence_refs.append("prediction_input_" + task.lower().replace("-", "_"))
    return plans


def reject_labels(value, path="input"):
    if isinstance(value, dict):
        for k, v in value.items():
            if k in FORBIDDEN:
                raise ValueError(f"forbidden_supervision_field: {path}.{k}")
            reject_labels(v, path + "." + k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            reject_labels(v, f"{path}[{i}]")


def validate_input(task, value, images):
    if not isinstance(value, dict) or not value:
        raise ValueError("missing_input: task input must be a nonempty object")
    reject_labels(value)
    if (
        not isinstance(images, list)
        or len(images) > MAX_IMAGES_PER_REQUEST
        or any(not isinstance(p, str) for p in images)
    ):
        raise ValueError(f"invalid_input: images must be at most {MAX_IMAGES_PER_REQUEST} explicit local paths")
    required = specs()[task]["required_input_fields"]
    missing = [k for k in required if value.get(k) in (None, {}, [], "")]
    if missing:
        raise ValueError("missing_input: " + ",".join(missing))
    if task == "M1-05":
        rows = value["prenatal_snapshot"].get("records", [])
        if not rows:
            raise ValueError("missing_input: prenatal_snapshot.records")
        if any(float(r["ga_weeks"]) > 28 for r in rows if r.get("ga_weeks") is not None):
            raise ValueError("future_input: M1-05 includes observation after week 28")
    if task == "M4-02" and value.get("prior_cesarean") is not True:
        raise ValueError("not_applicable: prior cesarean is not confirmed")
    if task == "M4-06":
        if value.get("prediction_point") != "preoperative":
            raise ValueError("invalid_prediction_point: expected preoperative")
        if not value.get("imaging_reports") and not images:
            raise ValueError("missing_input: preoperative imaging/report")
    if task == "M3-04":
        cutoff = value["predictionCutoff"].get("recordTime")
        for event in value["events"]:
            if cutoff and event.get("recordTime") and str(event["recordTime"])[:10] > str(cutoff)[:10]:
                raise ValueError("future_input: growth event after cutoff")
    if task == "M5-03":
        fields = {
            "apgar_1m",
            "apgar_5m",
            "apgar_10m",
            "asphyxia",
            "positive_pressure_ventilation",
            "postbirth_first_blood_gas_ph",
        }
        for item in value["items"]:
            if item.get("answer_model") != "self":
                raise ValueError("invalid_input: M5-03 aggregate requires self items")
            if item.get("template_ref") not in value["templates"] or item.get("context_ref") not in value["contexts"]:
                raise ValueError("invalid_input: unresolved template/context reference")
            if set(value["templates"][item["template_ref"]].get("response_schema", {})) != fields:
                raise ValueError("invalid_input: M5-03 requires the versioned fixed6 template")


def binding_items(bindings):
    result = []
    for raw_key, binding in (bindings or {}).items():
        key = task_id(raw_key)
        if not key or key not in specs():
            raise ValueError("Unknown prediction task: " + str(raw_key))
        if not isinstance(binding, dict):
            raise ValueError("Prediction binding must be an object")
        reject_labels(binding)
        result.append(
            EvidenceItem(
                evidence_id="prediction_input_" + key.lower().replace("-", "_"),
                evidence_type="general",
                summary=key + " " + specs()[key]["name"] + "：已提供任务原生输入；仅预测工具读取内容。",
                content={"prediction_task_id": key, **copy.deepcopy(binding)},
                source_path="prediction_inputs." + key,
                keywords=[key, specs()[key]["tool_name"]],
            )
        )
    return result


def prompt_evidence(item):
    from .clinical_context import evidence_view

    return evidence_view(item)


def opinion_tool_view(item):
    value = item.model_dump() if hasattr(item, "model_dump") else copy.deepcopy(item)
    result = value.get("result")
    if isinstance(result, dict) and result.get("service") == "8050_prediction":
        value["arguments"] = {"input_refs": result.get("input_refs", [])}
        result["input_summary"] = {k: v for k, v in result.get("input_summary", {}).items() if k != "generation_audit"}
    else:
        from .clinical_context import bounded_value

        omissions = {}
        protected = (
            {
                key: copy.deepcopy(child)
                for key, child in (result or {}).items()
                if key in {"output", "prediction", "predicted_label", "predicted_labels", "labels", "confidence"}
            }
            if isinstance(result, dict)
            else {}
        )
        value.pop("arguments", None)
        value = bounded_value(value, omissions=omissions)
        if isinstance(value.get("result"), dict):
            value["result"].update(protected)
        if omissions:
            value["coverage"] = {"complete": False, "omissions": omissions}
    return value


def collect_task_predictions(department_outputs, *, include_revisions=True):
    predictions = []
    for department in department_outputs:
        for tool in department.tool_results:
            tid = task_id(tool.task_name)
            if not tid:
                continue
            raw = tool.result if isinstance(tool.result, dict) else {}
            predictions.append(
                {
                    "task_id": tid,
                    "tool_name": tool.task_name,
                    "agent_id": department.agent_id,
                    "status": raw.get("status", tool.status),
                    "output": copy.deepcopy(raw.get("output")),
                    "result_id": raw.get("result_id"),
                    "model_name": raw.get("model_name"),
                    "input_refs": list(tool.input_evidence_refs),
                    "error": raw.get("error") or tool.error,
                }
            )
    if include_revisions:
        for department in department_outputs:
            for revision in getattr(department, "prediction_revisions", []):
                for prediction in predictions:
                    if prediction["agent_id"] == department.agent_id and prediction["task_id"] == revision["task_id"]:
                        prediction.update(
                            output=copy.deepcopy(revision["after"]),
                            prediction_source="department_reflection",
                            tool_result_id=prediction.get("result_id"),
                            result_id=None,
                            tool_model_name=prediction.get("model_name"),
                            model_name=revision["model_name"],
                        )
    return predictions


def detect_prediction_conflicts(department_outputs):
    """Compare explicit predictions for the same task/input, not confidence."""
    from itertools import combinations

    ignored = {"confidence", "overall_confidence", "key_evidence"}

    def clinical(value):
        if isinstance(value, dict):
            return {k: clinical(v) for k, v in value.items() if k not in ignored}
        if isinstance(value, list):
            return [clinical(v) for v in value]
        return value

    predictions = [p for p in collect_task_predictions(department_outputs) if p["status"] == "success"]
    conflicts = []
    for left, right in combinations(predictions, 2):
        if left["task_id"] != right["task_id"] or left["agent_id"] == right["agent_id"]:
            continue
        if set(left["input_refs"]) != set(right["input_refs"]):
            continue
        if clinical(left["output"]) == clinical(right["output"]):
            continue
        key = "|".join([left["task_id"], *sorted([left["agent_id"], right["agent_id"]])])
        conflicts.append(
            {
                "conflict_id": "prediction_conflict_" + hashlib.sha256(key.encode()).hexdigest()[:12],
                "conflict_type": "other",
                "task_id": left["task_id"],
                "title": left["task_id"] + "预测不一致",
                "agents_involved": [left["agent_id"], right["agent_id"]],
                "description": "同一任务及输入的结构化预测存在差异。",
                "evidence_refs": list(left["input_refs"]),
                "predictions": [left, right],
            }
        )
    return conflicts


def refine_prediction(plan, evidence_items):
    task = task_id(plan.task_name)
    candidates = [
        e for e in evidence_items if isinstance(e.content, dict) and e.content.get("prediction_task_id") == task
    ]
    if len(candidates) != 1:
        return plan.model_copy(
            update={
                "arguments": {},
                "input_status": "missing_input",
                "missing_information": ["提供唯一的prediction_inputs." + task + "原生任务快照"],
            }
        )
    item = candidates[0]
    binding = item.content
    value = binding.get("input")
    images = binding.get("images", [])
    try:
        validate_input(task, value, images)
    except ValueError as exc:
        return plan.model_copy(
            update={"arguments": {}, "input_status": "missing_input", "missing_information": [str(exc)]}
        )
    return plan.model_copy(
        update={
            "task_name": specs()[task]["tool_name"],
            "arguments": {
                "input": copy.deepcopy(value),
                "images": copy.deepcopy(images),
                "input_refs": [item.evidence_id],
            },
            "input_evidence_refs": [item.evidence_id],
            "input_status": "ready",
            "missing_information": [],
        }
    )


def image_part(path, task):
    from PIL import Image, ImageOps

    path = Path(path).expanduser().resolve()
    with Image.open(path) as source:
        # All seven-task image inputs follow the retrained 768x768 RGB profile.
        # Preserve anatomy by scaling proportionally and letterboxing instead of stretching.
        im = ImageOps.exif_transpose(source).convert("RGB")
        im = ImageOps.pad(im, (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
        stream = io.BytesIO()
        im.save(stream, format="PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()},
    }


def messages_for(task, value, images):
    spec = specs()[task]
    validate_input(task, value, images)
    if task == "M1-03":
        value = {
            "task_id": task,
            "prediction_window": {
                k: v for k, v in value["input_window"].items() if k in {"start_time_inclusive", "end_time_exclusive"}
            },
            "patient_input": value["patient_input"],
        }
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    content = [*[image_part(p, task) for p in images], {"type": "text", "text": text}] if images else text
    return [{"role": "system", "content": spec["system_prompt"]}, {"role": "user", "content": content}]


def normalize_prediction_contract(task, value, normalizations=None):
    """Apply deterministic task semantics after schema validation."""
    result = copy.deepcopy(value)
    if (
        task == "M1-03"
        and result.get("early_onset_preeclampsia") is True
        and result.get("incident_gestational_hypertension") is not False
    ):
        previous = result.get("incident_gestational_hypertension")
        result["incident_gestational_hypertension"] = False
        if normalizations is not None:
            normalizations.append(
                {
                    "field": "incident_gestational_hypertension",
                    "model_value": previous,
                    "normalized_value": False,
                    "rule": "early_onset_preeclampsia excludes incident_gestational_hypertension",
                }
            )
    return result


def parse_prediction(task, raw, normalizations=None):
    parsed = parse_model_json(raw).value
    spec = specs()[task]
    if task == "M2-09" and isinstance(parsed, dict) and "opinion" in parsed:
        candidates = []
        for answer in parsed["opinion"].get("answers", []):
            text = answer.get("answer", "")
            if text.startswith("RESULT_JSON:"):
                candidates.append(parse_model_json(text[len("RESULT_JSON:") :]).value)
        if len(candidates) != 1:
            raise ValueError("schema_error: ambiguous/missing M2-09 prediction")
        parsed = candidates[0]
    schema = spec.get("lora_output_schema", spec["output_schema"])
    jsonschema.validate(parsed, schema)
    parsed = normalize_prediction_contract(task, parsed, normalizations)
    if task == "M3-04":
        percentile = parsed["efw_percentile"]
        category = (
            None if percentile is None else "lt10" if percentile < 10 else "gt90" if percentile > 90 else "10to90"
        )
        if parsed["growth_category"] != category:
            if normalizations is not None:
                normalizations.append(
                    {
                        "field": "growth_category",
                        "model_value": parsed["growth_category"],
                        "derived_value": category,
                        "rule": "EFW percentile <10 / [10,90] / >90",
                    }
                )
            parsed["growth_category"] = category
    return parsed


def _resolve_vllm_api_key() -> str:
    """Resolve vLLM API key with identical precedence to scripts/serving/serve_four_specialties.sh."""
    for env_name in ("CLINMAIA_VLLM_API_KEY", "VLLM_API_KEY", "MDT_WORKER_VLLM_API_KEY"):
        value = os.environ.get(env_name, "").strip()
        if value and value != "EMPTY":
            return value
    return "EMPTY"


async def model_call(messages, model, max_tokens, operation, metadata):
    from .common.call_llm import get_llm_response

    task = operation.split(".")[-1]
    spec = specs()[task]
    schema = spec["output_schema"] if ".enrich." in operation else spec.get("lora_output_schema", spec["output_schema"])
    configured = os.environ.get("MDT_PREDICTION_VLLM_BASE_URLS", "")
    endpoints = [item.strip().rstrip("/") for item in configured.split(",") if item.strip()]
    if not endpoints:
        endpoints = [os.environ.get("MDT_PREDICTION_VLLM_BASE_URL", "http://127.0.0.1:28086/v1").rstrip("/")]
    start = next(_PREDICTION_ENDPOINT_COUNTER) % len(endpoints)
    errors = []
    api_key = _resolve_vllm_api_key()
    for attempt, base_url in enumerate(endpoints[start:] + endpoints[:start], start=1):
        try:
            response = await get_llm_response(
                messages,
                model=model,
                temp=0,
                max_tokens=max_tokens,
                stream=False,
                base_url=base_url,
                api_key=api_key,
                enable_thinking=False,
                mm_processor_kwargs=None,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "task_prediction", "strict": True, "schema": schema},
                },
                telemetry_metadata={"operation": operation, "endpoint_attempt": attempt, **metadata},
            )
            return str(response.content)
        except Exception as exc:
            errors.append(f"{base_url}: {exc}")
    raise RuntimeError("all prediction endpoints failed: " + " | ".join(errors))


SPECIALTY_LORA_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "maternal_medicine": ("MDT_MATERNAL_LORA_PATH", "MDT_MATERNAL_MEDICINE_LORA_PATH", "MATERNAL_LORA_PATH"),
    "fetal_medicine": ("MDT_FETAL_LORA_PATH", "MDT_FETAL_MEDICINE_LORA_PATH", "FETAL_LORA_PATH"),
    "general_obstetrics": ("MDT_OBSTETRICS_LORA_PATH", "MDT_GENERAL_OBSTETRICS_LORA_PATH", "OBSTETRICS_LORA_PATH"),
    "neonatology": ("MDT_NEONATOLOGY_LORA_PATH", "NEONATOLOGY_LORA_PATH"),
}


def _adapter_env_configured(specialty_id: str) -> bool:
    return any(bool(os.environ.get(env_key, "").strip()) for env_key in SPECIALTY_LORA_ENV_KEYS.get(specialty_id, ()))


async def predict(task_or_name, sample, owner=""):
    task = task_id(task_or_name)
    if not task:
        raise ValueError("Unknown prediction task")
    spec = specs()[task]
    started = time.monotonic()
    stages = []
    refs = list(sample.get("input_refs", []))
    value = sample.get("input")
    images = sample.get("images", [])
    prompt_digest = hashlib.sha256(str(spec.get("system_prompt") or "").encode("utf-8")).hexdigest()
    result = ModelTaskResult(
        result_id="prediction_" + uuid4().hex[:12],
        task_id=spec["tool_name"],
        task_name=spec["name"],
        status="failed",
        requested_by_agent=owner,
        owner_agents=[spec["specialty_id"]],
        service="8050_prediction",
        endpoint="/predictions/" + task,
        model_name=spec["model"],
        model_version=os.environ.get("MDT_RUN_VERSION", "unversioned") + ":" + spec["prompt_version"],
        input_refs=refs,
        evidence_refs=refs,
        clinical_impact="high",
        input_summary={
            "task_id": task,
            "prompt_version": spec["prompt_version"],
            "images": len(images),
            "configured_adapter_name": spec["model"],
            "adapter_configured": _adapter_env_configured(spec["specialty_id"]),
            "system_prompt_sha256": prompt_digest,
        },
    )
    phase = "input_validation"
    try:
        if owner and owner != spec["specialty_id"]:
            raise ValueError("not_applicable: wrong specialty owner")
        messages = messages_for(task, value, images)
        result.input_summary["input_sha256"] = hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        phase = "prediction_model"
        raw = await model_call(
            messages, spec["model"], spec["max_tokens"], "prediction." + task, {"agent_id": spec["specialty_id"]}
        )
        stages.append({"stage": phase, "model": spec["model"], "raw_output": raw})
        phase = "prediction_schema"
        normalizations = []
        prediction = parse_prediction(task, raw, normalizations)
        result.input_summary["output_normalizations"] = normalizations
        result.input_summary["validation_scope"] = (
            "schema, identity and derived percentile category; clinical evidence support not certified"
        )
        if spec.get("enrichment_system_prompt"):
            phase = "prediction_enrichment"
            visible = {"task_input": value, "input_refs": refs, "fixed_lora_prediction": prediction}
            raw = await model_call(
                [
                    {"role": "system", "content": spec["enrichment_system_prompt"]},
                    {"role": "user", "content": json.dumps(visible, ensure_ascii=False)},
                ],
                os.environ.get("MDT_BASE_LLM_MODEL_NAME", "qwen3.5-9b"),
                2048,
                "prediction.enrich." + task,
                {},
            )
            stages.append({"stage": phase, "model": "base", "raw_output": raw})
            full = parse_model_json(raw).value
            jsonschema.validate(full, spec["output_schema"])
            core_corrections = [k for k, v in prediction.items() if full.get(k) != v]
            if core_corrections:
                result.input_summary["enrichment_core_corrections"] = core_corrections
            full.update(copy.deepcopy(prediction))
            jsonschema.validate(full, spec["output_schema"])
            prediction = full
        if task == "M5-03":
            if prediction["request_id"] != value["request_id"]:
                raise ValueError("request_id mismatch")
            if [x["question_id"] for x in prediction["replies"]] != [x["question_id"] for x in value["items"]]:
                raise ValueError("question identity/order mismatch")
            for reply, item in zip(prediction["replies"], value["items"], strict=True):
                if reply["question"] != value["templates"][item["template_ref"]]["question"]:
                    raise ValueError("question text mismatch")
        result.status = "success"
        result.output = prediction
        result.output_summary = json.dumps(prediction, ensure_ascii=False)
        confidence = prediction.get("confidence", prediction.get("overall_confidence"))
        result.confidence = (
            "unknown" if confidence is None else "high" if confidence >= 80 else "medium" if confidence >= 50 else "low"
        )
        result.input_summary["confidence_kind"] = "uncalibrated_model_self_report"
    except Exception as exc:
        result.error = f"{phase}: {type(exc).__name__}: {exc}"
        if phase == "input_validation":
            result.status = "skipped" if "not_applicable" in str(exc) else "missing_input"
            result.missing_fields = [str(exc)]
    result.latency_ms = int((time.monotonic() - started) * 1000)
    result.input_summary["generation_audit"] = stages
    return result
