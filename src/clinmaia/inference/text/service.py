"""ClinMAIA Text modality inference service delegating to the shared LoRA runtime."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ..app import verify_inference_request_auth
from ..device_config import base_model_path_for
from ..shared_lora_runtime import (
    get_shared_lora_handle,
    read_adapter_base_model_path,
    run_with_shared_lora,
    service_lora_task_config,
    shared_lora_runtime_snapshot,
)
from . import clinical_tools, infer as multitask_infer

SERVICE_NAME = "text_tools_service"
TASK_TYPE = "text-tools"
PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_MULTITASK_ADAPTER_PATH = Path("models") / "lora" / "8020" / "text" / "qwen35-9b"
MULTITASK_ADAPTER_NAME = "text_multitask_all"

TASK_METADATA: dict[str, dict[str, Any]] = {
    "task17_1_delivery_outcome_classification": {
        "title": "Delivery outcome classification",
        "description": "Classify delivery outcome from obstetric clinical text or structured JSON.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task2_1_gdm_ogtt_eval": {
        "title": "Gestational diabetes mellitus (GDM) classification",
        "description": "Assess GDM presence from OGTT, HbA1c, and gestational-age clinical text or JSON.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task5_1_lactation_drug_safety": {
        "title": "Lactation drug safety advice",
        "description": "Retrieve LactMed drug safety information and synthesize maternal-fetal guidance.",
        "required_fields": ["drug_names"],
        "optional_fields": [],
    },
    "task8_2_lactation_risk_level": {
        "title": "Lactation drug Hale L1-L5 risk level",
        "description": "Estimate Hale L1-L5 lactation risk levels from LactMed summaries.",
        "required_fields": ["drug_names"],
        "optional_fields": [],
    },
    "task25_1_interpret_excel_lab_report": {
        "title": "Structured laboratory & exam report interpretation",
        "description": "Interpret structured lab and diagnostic exam records with optional clinical context.",
        "required_fields": ["records"],
        "optional_fields": ["patient_id", "clinical_context"],
    },
    "task3_1_immune_infection_label": {
        "title": "Maternal immune/infection risk classification",
        "description": "Classify immune/infection status from TORCH, CRP, PCT, CBC, and autoimmune labs.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task4_1_maternal_thrombosis_risk": {
        "title": "Maternal thrombosis risk classification",
        "description": "Classify maternal thrombosis risk from coagulation labs, BMI, and risk factors.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task8_1_neonatal_feeding_labels": {
        "title": "Neonatal feeding & lactation label extraction",
        "description": "Extract structured neonatal feeding and lactation management labels.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task8_1_lactation_labels": {
        "title": "Lactation management label extraction",
        "description": "Extract structured lactation-management labels via the multitask text LoRA.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task8_1_preterm_gut_labels": {
        "title": "Preterm feeding & gut ecology label extraction",
        "description": "Extract preterm-feeding and gut-ecology labels via the multitask text LoRA.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
    "task20_1_pph_classification": {
        "title": "Postpartum hemorrhage (PPH) risk classification",
        "description": "Classify PPH risk from antenatal and intrapartum risk factors.",
        "required_fields": [],
        "optional_fields": ["input_text", "input_data", "max_new_tokens", "return_debug"],
    },
}

TASK_ALIASES: dict[str, str] = {task_name: task_name for task_name in TASK_METADATA}
TASK_ALIASES.update(
    {
        "task17_1": "task17_1_delivery_outcome_classification",
        "task17": "task17_1_delivery_outcome_classification",
        "delivery_outcome": "task17_1_delivery_outcome_classification",
        "task2_1": "task2_1_gdm_ogtt_eval",
        "task2": "task2_1_gdm_ogtt_eval",
        "text_task2": "task2_1_gdm_ogtt_eval",
        "gdm_ogtt": "task2_1_gdm_ogtt_eval",
        "gdm_ogtt_eval": "task2_1_gdm_ogtt_eval",
        "task5_1": "task5_1_lactation_drug_safety",
        "lactation_drug_safety": "task5_1_lactation_drug_safety",
        "lactmed_drug_safety": "task5_1_lactation_drug_safety",
        "task8_2": "task8_2_lactation_risk_level",
        "lactation_risk_level": "task8_2_lactation_risk_level",
        "lactmed_risk_level": "task8_2_lactation_risk_level",
        "task25_1": "task25_1_interpret_excel_lab_report",
        "interpret_excel_lab_report": "task25_1_interpret_excel_lab_report",
        "interpret_lab_exam_records": "task25_1_interpret_excel_lab_report",
        "task3_1": "task3_1_immune_infection_label",
        "task3_text": "task3_1_immune_infection_label",
        "immune_infection": "task3_1_immune_infection_label",
        "task4_1": "task4_1_maternal_thrombosis_risk",
        "task4_text": "task4_1_maternal_thrombosis_risk",
        "maternal_thrombosis": "task4_1_maternal_thrombosis_risk",
        "task8_1": "task8_1_neonatal_feeding_labels",
        "task8": "task8_1_neonatal_feeding_labels",
        "neonatal_feeding": "task8_1_neonatal_feeding_labels",
        "task8_1_lactation": "task8_1_lactation_labels",
        "task8_lactation": "task8_1_lactation_labels",
        "lactation_labels": "task8_1_lactation_labels",
        "task8_1_preterm_gut": "task8_1_preterm_gut_labels",
        "task8_preterm_gut": "task8_1_preterm_gut_labels",
        "preterm_gut_labels": "task8_1_preterm_gut_labels",
        "task20_1": "task20_1_pph_classification",
        "text_task20": "task20_1_pph_classification",
        "pph_classification": "task20_1_pph_classification",
    }
)

PYTHON_TASKS = {
    "task5_1_lactation_drug_safety": clinical_tools.lactation_drug_safety,
    "task8_2_lactation_risk_level": clinical_tools.evaluate_lactation_risk_level,
    "task25_1_interpret_excel_lab_report": clinical_tools.interpret_excel_lab_report,
}

MULTITASK_TASK_KEYS: dict[str, str] = {
    "task17_1_delivery_outcome_classification": "task17_1",
    "task2_1_gdm_ogtt_eval": "task2_1",
    "task3_1_immune_infection_label": "task3_1",
    "task4_1_maternal_thrombosis_risk": "task4_1",
    "task8_1_neonatal_feeding_labels": "task8_lactation",
    "task8_1_lactation_labels": "task8_lactation",
    "task8_1_preterm_gut_labels": "task8_preterm_gut",
    "task20_1_pph_classification": "task20_1",
}

JSON_LABEL_MODEL_TASKS = {"task8_lactation", "task8_preterm_gut"}

_service: TextMultitaskLoraService | None = None
_service_error: str | None = None
_service_init_lock = threading.Lock()
_modules: dict[str, Any] = dict(PYTHON_TASKS)
_module_errors: dict[str, str] = {}


@dataclass(frozen=True)
class TextMultitaskConfig:
    base_model_path: str
    adapter_path: Path
    processor_path: Path
    dtype_name: str
    device: str
    device_map: str | None
    runtime_mode: str
    prompt_style: str


def _multitask_config_entry() -> Any | None:
    return service_lora_task_config("text_tools").get(MULTITASK_ADAPTER_NAME)


def _env_path(name: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return Path(value).expanduser()
    return default


def _multitask_adapter_path() -> Path:
    config = _multitask_config_entry()
    if config is not None:
        return Path(config.adapter_path)
    return _env_path("TEXT_MULTITASK_LORA_ADAPTER_PATH", DEFAULT_MULTITASK_ADAPTER_PATH) or DEFAULT_MULTITASK_ADAPTER_PATH


def _multitask_processor_path() -> Path:
    config = _multitask_config_entry()
    if config is not None and config.processor_path is not None:
        return Path(config.processor_path)
    return _env_path("TEXT_MULTITASK_PROCESSOR_PATH", _multitask_adapter_path()) or _multitask_adapter_path()


def _multitask_base_model_path(adapter_path: Path) -> str:
    config = _multitask_config_entry()
    if config is not None:
        env_var = config.base_model_env_var
        if isinstance(env_var, str) and env_var.strip():
            value = os.environ.get(env_var)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if isinstance(config.base_model_path, str) and config.base_model_path.strip():
            return config.base_model_path.strip()
    adapter_base_model = read_adapter_base_model_path(adapter_path)
    if adapter_base_model:
        return adapter_base_model
    if config is not None and isinstance(config.default_base_model_path, str) and config.default_base_model_path.strip():
        return config.default_base_model_path.strip()
    return base_model_path_for("text", "TEXT_BASE_MODEL_PATH")


def _multitask_runtime_mode() -> str:
    config = _multitask_config_entry()
    configured_mode = config.runtime_mode if config is not None else "shared"
    mode = os.environ.get("TEXT_TOOLS_LORA_RUNTIME", configured_mode).strip().lower()
    return "shared" if mode in {"shared", "shared_base", "shared_base_model"} else "dedicated"


def _load_dedicated_model(config: TextMultitaskConfig) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map.get(config.dtype_name.strip().lower())
    if dtype is None:
        raise ValueError(f"unsupported TEXT_MODEL_DTYPE: {config.dtype_name}")

    tokenizer: Any
    try:
        tokenizer = cast(Any, AutoTokenizer.from_pretrained(str(config.processor_path), trust_remote_code=True, use_fast=False))
    except Exception:
        tokenizer = cast(Any, AutoTokenizer.from_pretrained(config.base_model_path, trust_remote_code=True, use_fast=False))
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if getattr(tokenizer, "pad_token_id", None) is None and eos_token_id is not None:
        tokenizer.pad_token_id = eos_token_id

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if config.device_map:
        load_kwargs["device_map"] = config.device_map
    base_model: Any = AutoModelForCausalLM.from_pretrained(config.base_model_path, **load_kwargs)
    model: Any = PeftModel.from_pretrained(base_model, str(config.adapter_path), adapter_name=MULTITASK_ADAPTER_NAME)
    model.eval()
    if not config.device_map:
        model = model.to(config.device if config.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    return model, tokenizer


def load_service_config() -> TextMultitaskConfig:
    import torch

    adapter_path = _multitask_adapter_path()
    config = _multitask_config_entry()
    device = (
        os.environ.get("TEXT_DEVICE")
        or os.environ.get("CLINMAIA_INFERENCE_DEVICE")
        or os.environ.get("UNIFIED_INFERENCE_DEVICE")
        or os.environ.get("INFERENCE_DEVICE")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    return TextMultitaskConfig(
        base_model_path=_multitask_base_model_path(adapter_path),
        adapter_path=adapter_path,
        processor_path=_multitask_processor_path(),
        dtype_name=os.environ.get("TEXT_MODEL_DTYPE", config.dtype if config is not None and config.dtype else "bfloat16"),
        device=device,
        device_map=os.environ.get("TEXT_DEVICE_MAP") or (config.device_map if config is not None else "auto"),
        runtime_mode=_multitask_runtime_mode(),
        prompt_style=os.environ.get("TEXT_PROMPT_STYLE", "alpaca"),
    )


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _serialize_input(sample: dict[str, Any]) -> str:
    if sample.get("input_text"):
        return str(sample["input_text"]).strip()
    if "input_data" not in sample:
        raise HTTPException(status_code=400, detail="input_text or input_data is required")
    input_data = sample["input_data"]
    return input_data.strip() if isinstance(input_data, str) else json.dumps(input_data, ensure_ascii=False)


def _default_max_new_tokens(task_name: str) -> int:
    return {
        "task17_1_delivery_outcome_classification": 32,
        "task2_1_gdm_ogtt_eval": 32,
        "task3_1_immune_infection_label": 32,
        "task4_1_maternal_thrombosis_risk": 64,
        "task8_1_neonatal_feeding_labels": 160,
        "task8_1_lactation_labels": 160,
        "task8_1_preterm_gut_labels": 160,
        "task20_1_pph_classification": 32,
    }.get(task_name, 64)


def _parse_json_prediction(prediction: str) -> Any:
    try:
        return json.loads(prediction)
    except Exception:
        return prediction


class TextMultitaskLoraService:
    """Thread-safe multitask text LoRA inference runner."""

    def __init__(self, config: TextMultitaskConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        if config.runtime_mode == "shared":
            configured = _multitask_config_entry()
            handle = get_shared_lora_handle(
                adapter_name=MULTITASK_ADAPTER_NAME,
                base_model_path=config.base_model_path,
                adapter_path=config.adapter_path,
                model_family=configured.model_family if configured is not None else "causal_lm",
                processor_path=config.processor_path,
                dtype_name=config.dtype_name,
                device_map=config.device_map,
                runtime_group=configured.runtime_group if configured is not None else "general",
            )
            self.model = handle.model
            self.tokenizer = handle.tokenizer
        else:
            self.model, self.tokenizer = _load_dedicated_model(config)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "loaded": True,
            "source": SERVICE_NAME,
            "adapter_name": MULTITASK_ADAPTER_NAME,
            "base_model_path": self.config.base_model_path,
            "adapter_path": str(self.config.adapter_path),
            "processor_path": str(self.config.processor_path),
            "device": self.config.device,
            "device_map": self.config.device_map,
            "dtype": self.config.dtype_name,
            "lora_runtime": self.config.runtime_mode,
            "prompt_style": self.config.prompt_style,
            "shared_lora_runtimes": shared_lora_runtime_snapshot(),
        }

    def predict(self, task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
        model_task_key = MULTITASK_TASK_KEYS[task_name]
        input_text = _serialize_input(sample)
        max_new_tokens = int(sample.get("max_new_tokens", _default_max_new_tokens(task_name)))
        return_debug = bool(sample.get("return_debug", False))
        prompt_text = multitask_infer.build_prompt(model_task_key, input_text, self.config.prompt_style, self.tokenizer)

        with self._lock:
            try:
                if self.config.runtime_mode == "shared":
                    configured = _multitask_config_entry()

                    def callback(handle: Any) -> str:
                        return multitask_infer.generate(
                            model=handle.model,
                            tokenizer=handle.tokenizer,
                            prompt=prompt_text,
                            device=self.config.device,
                            max_new_tokens=max_new_tokens,
                        )

                    raw_output, handle = run_with_shared_lora(
                        adapter_name=MULTITASK_ADAPTER_NAME,
                        base_model_path=self.config.base_model_path,
                        adapter_path=self.config.adapter_path,
                        callback=callback,
                        model_family=configured.model_family if configured is not None else "causal_lm",
                        processor_path=self.config.processor_path,
                        dtype_name=self.config.dtype_name,
                        device_map=self.config.device_map,
                        runtime_group=configured.runtime_group if configured is not None else "general",
                    )
                    base_model_path = handle.base_model_path
                else:
                    raw_output = multitask_infer.generate(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        prompt=prompt_text,
                        device=self.config.device,
                        max_new_tokens=max_new_tokens,
                    )
                    base_model_path = self.config.base_model_path
            finally:
                _empty_cuda_cache()

        prediction = multitask_infer.parse_prediction(model_task_key, str(raw_output))
        result: dict[str, Any] = {
            "tool_name": task_name,
            "model_task_key": model_task_key,
            "final_output": raw_output,
        }
        if model_task_key in JSON_LABEL_MODEL_TASKS:
            result["predicted_labels"] = _parse_json_prediction(prediction)
        else:
            result["predicted_label"] = prediction
        if return_debug:
            result.update(
                {
                    "input_text": input_text,
                    "prompt_text": prompt_text,
                    "parsed_output": prediction,
                    "adapter_path": str(self.config.adapter_path),
                    "base_model_path": base_model_path,
                    "lora_runtime": self.config.runtime_mode,
                    "prompt_style": self.config.prompt_style,
                }
            )
        return result


def get_service() -> TextMultitaskLoraService:
    global _service
    global _service_error
    if _service is not None:
        return _service
    with _service_init_lock:
        if _service is not None:
            return _service
        if _service_error is not None:
            raise HTTPException(status_code=503, detail=_service_error)
        try:
            _service = TextMultitaskLoraService(load_service_config())
            return _service
        except Exception as exc:
            _service_error = f"failed to initialize {SERVICE_NAME} multitask LoRA: {exc}"
            raise HTTPException(status_code=503, detail=_service_error) from exc


def multitask_lora_status() -> dict[str, Any]:
    if _service is not None:
        return _service.health()
    if _service_error is not None:
        return {"status": "error", "loaded": False, "error": _service_error}
    return {
        "status": "not_loaded",
        "loaded": False,
        "adapter_name": MULTITASK_ADAPTER_NAME,
        "adapter_path": str(_multitask_adapter_path()),
        "lora_runtime": _multitask_runtime_mode(),
    }


def _resolve_task_name(task_name: Any) -> str:
    if not isinstance(task_name, str) or not task_name.strip():
        raise HTTPException(status_code=400, detail="task_name must be a non-empty string")
    if task_name not in TASK_ALIASES:
        raise HTTPException(status_code=404, detail=f"unsupported task_name: {task_name}")
    return TASK_ALIASES[task_name]


def _validate_sample(task_name: str, sample: Any) -> dict[str, Any]:
    if not isinstance(sample, dict):
        raise HTTPException(status_code=400, detail="sample must be a JSON object")
    missing = [field for field in TASK_METADATA[task_name]["required_fields"] if field not in sample]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={"message": "missing required field(s)", "task_name": task_name, "missing_fields": missing},
        )
    return sample


def _predict_lora_sync(canonical: str, validated: dict[str, Any]) -> dict[str, Any]:
    return get_service().predict(canonical, validated)


async def _predict(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    canonical = _resolve_task_name(task_name)
    validated = _validate_sample(canonical, sample)
    if canonical in PYTHON_TASKS:
        try:
            return await PYTHON_TASKS[canonical](validated)
        except HTTPException:
            raise
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"{canonical} failed: {exc}") from exc
    try:
        return await asyncio.to_thread(_predict_lora_sync, canonical, validated)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc


def _task_entries() -> list[dict[str, Any]]:
    return [
        {
            "task_name": task_name,
            "source": SERVICE_NAME,
            "type": TASK_TYPE,
            "route_aliases": sorted(
                alias for alias, mapped in TASK_ALIASES.items() if mapped == task_name and alias != task_name
            ),
            "loaded": True if task_name in PYTHON_TASKS else _service is not None,
            "load_strategy": "clinical_llm_helper" if task_name in PYTHON_TASKS else "lazy_singleton_multitask_lora",
            "adapter_path": str(_multitask_adapter_path()) if task_name in MULTITASK_TASK_KEYS else None,
            "model_task_key": MULTITASK_TASK_KEYS.get(task_name),
            **metadata,
        }
        for task_name, metadata in TASK_METADATA.items()
    ]


def create_app(*, api_key: str | None = None) -> FastAPI:
    app = FastAPI(title="ClinMAIA Text Modality Inference Service", version="1.0.0")

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "task_count": len(TASK_METADATA),
            "loaded_python_tasks": sorted(PYTHON_TASKS),
            "multitask_lora": multitask_lora_status(),
            "shared_lora_runtimes": shared_lora_runtime_snapshot(),
            "module_errors": dict(_module_errors),
        }

    @app.get("/tasks")
    def tasks(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return {"supported_tasks": _task_entries()}

    @app.post("/predict")
    async def predict(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        return await _predict(str(payload.get("task_name") or ""), payload.get("sample", {}))

    @app.post("/predict/{task_name}")
    async def predict_by_path(task_name: str, request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        sample = payload.get("sample", payload)
        return await _predict(task_name, sample)

    return app
