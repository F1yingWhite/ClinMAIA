"""Shared Qwen3.5-VL + obstetrics LoRA runtime for ClinMAIA imaging tasks."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image as PILImage

from ..device_config import base_model_path_for
from ..shared_lora_runtime import (
    get_shared_lora_handle,
    read_adapter_base_model_path,
    run_with_shared_lora,
    service_lora_task_config,
)
from .formatters import (
    format_amniotic_fluid_volume,
    format_classify_cervical_image_type,
    format_classify_chest_xray_image,
    format_classify_fetal_ultrasound_image,
    format_classify_fetal_ultrasound_plane,
    format_estimate_food_nutrition_from_image,
    format_fetal_segmentation,
    format_generate_ultrasound_report,
    format_measure_fetal_head_circumference,
    format_postpartum_hemorrhage_risk,
    format_predict_fundus_multilabel_conditions,
    format_umbilical_cord_abnormality,
)
from .parse_utils import strip_model_output
from .prompts import (
    build_user_prompt,
    max_new_tokens_for_task,
    parse_task_output,
    system_prompt_for_task,
)

CV_DIR = Path(__file__).resolve().parent
DEFAULT_VLM_ADAPTER_PATH = CV_DIR / "cv_models" / "qwen3.5-9b"

CV_VLM_TASK_BY_API: dict[str, str] = {
    "estimate_food_nutrition_from_image": "nutrition_estimation",
    "classify_fetal_ultrasound_image": "fetal_segmentation",
    "localize_fetal_region_ellipse": "fetal_segmentation_ellipse",
    "classify_fetal_ultrasound_plane": "fetal_plane_classification",
    "measure_fetal_head_circumference": "head_circumference_measurement",
    "classify_cervical_image_type": "cervix_classification",
    "predict_fundus_multilabel_conditions": "fundus_multilabel",
    "generate_ultrasound_report": "ultrasound_report_generation",
    "amniotic_fluid_volume": "amniotic_fluid_volume",
    "umbilical_cord_abnormality": "umbilical_cord_abnormality",
    "postpartum_hemorrhage_risk": "postpartum_hemorrhage_risk",
    "classify_chest_xray_image": "chest_xray_classification",
}


def vlm_enabled_for(api_task: str) -> bool:
    if api_task not in CV_VLM_TASK_BY_API:
        return False
    backend = os.environ.get("CV_BACKEND", "vlm").strip().lower()
    return backend not in {"legacy", "cnn", "old"}


def _vlm_adapter_path() -> Path:
    raw = os.environ.get("CLINMAIA_CV_VLM_ADAPTER_PATH") or os.environ.get("CV_VLM_ADAPTER_PATH")
    if raw and raw.strip():
        return Path(raw).expanduser()
    config = service_lora_task_config("cv_tools").get("cv_obstetrics_vlm")
    if config is not None:
        return config.adapter_path
    return DEFAULT_VLM_ADAPTER_PATH


def _vlm_base_model_path(adapter_path: Path) -> str:
    env = os.environ.get("CLINMAIA_CV_VLM_BASE_MODEL_PATH") or os.environ.get("CV_VLM_BASE_MODEL_PATH")
    if env and env.strip():
        return env.strip()
    config = service_lora_task_config("cv_tools").get("cv_obstetrics_vlm")
    if config is not None:
        env_var = config.base_model_env_var
        if env_var:
            value = os.environ.get(env_var)
            if value and value.strip():
                return value.strip()
        if config.base_model_path:
            return config.base_model_path
        if config.default_base_model_path:
            return config.default_base_model_path
    adapter_config_base_model_path = read_adapter_base_model_path(adapter_path)
    if adapter_config_base_model_path:
        return adapter_config_base_model_path
    return base_model_path_for("cv", "CV_VLM_BASE_MODEL_PATH")


def _vlm_max_image_size() -> int:
    return int(os.environ.get("CV_VLM_MAX_IMAGE_SIZE", "1024"))


def _vlm_max_new_tokens() -> int:
    return int(os.environ.get("CV_VLM_MAX_NEW_TOKENS", "2048"))


def _vlm_dtype_name() -> str:
    configured = os.environ.get("CV_VLM_DTYPE")
    if configured and configured.strip():
        return configured.strip()
    use_bf16 = os.environ.get("CV_VLM_BF16", "1").strip().lower() not in {"0", "false", "no"}
    return "bfloat16" if use_bf16 else "float32"


def _vlm_device_map() -> str | None:
    configured = os.environ.get("CV_VLM_DEVICE_MAP")
    if configured is not None:
        return configured.strip() or None
    config = service_lora_task_config("cv_tools").get("cv_obstetrics_vlm")
    return config.device_map if config is not None else "auto"


def _model_device(model: Any) -> Any:
    return next(model.parameters()).device


def _prepare_pil_image(image: Any, *, max_size: int) -> PILImage.Image:
    if not isinstance(image, PILImage.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image)!r}")
    rgb = image.convert("RGB")
    if max(rgb.size) > max_size:
        rgb.thumbnail((max_size, max_size), PILImage.Resampling.LANCZOS)
    return rgb


def _get_vlm_runtime() -> tuple[Any, Any, str]:
    adapter_path = _vlm_adapter_path()
    if not (adapter_path / "adapter_model.safetensors").exists():
        raise RuntimeError(f"CV VLM adapter weights not found under {adapter_path}")
    base_model_path = _vlm_base_model_path(adapter_path)
    config = service_lora_task_config("cv_tools").get("cv_obstetrics_vlm")
    handle = get_shared_lora_handle(
        adapter_name="cv_obstetrics_vlm",
        base_model_path=base_model_path,
        adapter_path=adapter_path,
        model_family=config.model_family if config is not None else "image_text",
        processor_path=config.processor_path if config is not None else adapter_path,
        dtype_name=_vlm_dtype_name(),
        device_map=_vlm_device_map(),
        runtime_group=config.runtime_group if config is not None else "general",
    )
    return handle.model, handle.processor, handle.base_model_path


def _run_with_vlm_runtime(callback: Callable[[Any, Any, str], Any]) -> Any:
    adapter_path = _vlm_adapter_path()
    if not (adapter_path / "adapter_model.safetensors").exists():
        raise RuntimeError(f"CV VLM adapter weights not found under {adapter_path}")
    base_model_path = _vlm_base_model_path(adapter_path)
    config = service_lora_task_config("cv_tools").get("cv_obstetrics_vlm")

    def wrapped(handle: Any) -> Any:
        return callback(handle.model, handle.processor, handle.base_model_path)

    result, _ = run_with_shared_lora(
        adapter_name="cv_obstetrics_vlm",
        base_model_path=base_model_path,
        adapter_path=adapter_path,
        callback=wrapped,
        model_family=config.model_family if config is not None else "image_text",
        processor_path=config.processor_path if config is not None else adapter_path,
        dtype_name=_vlm_dtype_name(),
        device_map=_vlm_device_map(),
        runtime_group=config.runtime_group if config is not None else "general",
    )
    return result


def _render_prompt(processor: Any, vlm_task: str, user_text: str) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt_for_task(vlm_task)},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    return str(
        processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def _generate_raw(
    model: Any,
    processor: Any,
    image: PILImage.Image,
    vlm_task: str,
    *,
    candidates: str | None = None,
) -> str:
    import torch

    user_text = build_user_prompt(vlm_task, candidates=candidates)
    text = _render_prompt(processor, vlm_task, user_text)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {key: value for key, value in inputs.items() if key != "mm_token_type_ids"}
    device = _model_device(model)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    max_new_tokens = max_new_tokens_for_task(vlm_task, _vlm_max_new_tokens())

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    prompt_tokens = inputs["input_ids"].shape[1]
    raw = str(processor.batch_decode(generated[:, prompt_tokens:], skip_special_tokens=True)[0]).strip()
    return strip_model_output(raw)


def _format_api_response(api_task: str, parsed: Any, **kwargs: Any) -> dict[str, Any]:
    if api_task == "estimate_food_nutrition_from_image":
        return format_estimate_food_nutrition_from_image(parsed, dish_id=kwargs.get("dish_id"))
    if api_task == "classify_fetal_ultrasound_plane":
        return format_classify_fetal_ultrasound_plane(parsed, patient_id=kwargs.get("patient_id"))
    if api_task == "measure_fetal_head_circumference":
        return format_measure_fetal_head_circumference(
            parsed,
            pixel_size_mm=float(kwargs["pixel_size_mm"]),
            annotation_image_url=kwargs.get("annotation_image_url"),
        )
    if api_task == "classify_cervical_image_type":
        return format_classify_cervical_image_type(parsed, image_name=kwargs.get("image_name"))
    if api_task == "predict_fundus_multilabel_conditions":
        return format_predict_fundus_multilabel_conditions(parsed)
    if api_task == "classify_fetal_ultrasound_image":
        return format_classify_fetal_ultrasound_image(parsed)
    if api_task == "localize_fetal_region_ellipse":
        result = format_fetal_segmentation(parsed)
        result.update(
            {
                "tool_name": "localize_fetal_region_ellipse",
                "representation": "fitted_ellipse",
                "coordinate_space": "image_pixels",
            }
        )
        if kwargs.get("patient_id") is not None:
            result["patient_id"] = kwargs["patient_id"]
        return result
    if api_task == "generate_ultrasound_report":
        return format_generate_ultrasound_report(parsed)
    if api_task == "amniotic_fluid_volume":
        return format_amniotic_fluid_volume(parsed)
    if api_task == "umbilical_cord_abnormality":
        return format_umbilical_cord_abnormality(parsed)
    if api_task == "postpartum_hemorrhage_risk":
        return format_postpartum_hemorrhage_risk(parsed)
    if api_task == "classify_chest_xray_image":
        return format_classify_chest_xray_image(parsed, image_name=kwargs.get("image_name"))
    raise ValueError(f"unsupported CV VLM API task: {api_task}")


def run_cv_vlm_api_task(api_task: str, image: Any, **kwargs: Any) -> dict[str, Any]:
    """Run one imaging API task through the shared Qwen3.5-VL LoRA adapter."""
    vlm_task = CV_VLM_TASK_BY_API[api_task]
    prepared = _prepare_pil_image(image, max_size=_vlm_max_image_size())
    raw = str(
        _run_with_vlm_runtime(
            lambda model, processor, _base_model_path: _generate_raw(model, processor, prepared, vlm_task)
        )
    )
    parsed = parse_task_output(vlm_task, raw)
    return _format_api_response(api_task, parsed, **kwargs)


def run_mri_report_generation(image: Any) -> str | None:
    """Generate a structured placenta MRI report from a 3x3 montage image."""
    prepared = _prepare_pil_image(image, max_size=_vlm_max_image_size())
    raw = str(
        _run_with_vlm_runtime(
            lambda model, processor, _base_model_path: _generate_raw(
                model, processor, prepared, "mri_report_generation"
            )
        )
    )
    parsed = parse_task_output("mri_report_generation", raw)
    if parsed is None:
        return None
    if isinstance(parsed, str):
        return parsed.strip() or None
    raise ValueError(f"mri_report_generation expected report text, got: {parsed!r}")
