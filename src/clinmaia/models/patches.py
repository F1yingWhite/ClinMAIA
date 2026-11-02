from __future__ import annotations

import inspect
from typing import Any


def is_auto_class(model_cls: Any) -> bool:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    return model_cls in {AutoModelForCausalLM, AutoModelForImageTextToText}


def ensure_tied_weight_metadata(model: Any) -> None:
    if hasattr(model, "all_tied_weights_keys"):
        return
    if hasattr(model, "post_init"):
        model.post_init()
    if not hasattr(model, "all_tied_weights_keys"):
        tied_keys = getattr(model, "_tied_weights_keys", None) or []
        model.all_tied_weights_keys = dict.fromkeys(tied_keys)


def ensure_generation_api(model_cls: Any) -> None:
    if hasattr(model_cls, "prepare_inputs_for_generation"):
        return

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return self.language_model.prepare_inputs_for_generation(input_ids, **kwargs)

    model_cls.prepare_inputs_for_generation = prepare_inputs_for_generation


def patch_text_only_forward(model_cls: Any) -> None:
    if not hasattr(model_cls, "forward"):
        return
    forward_params = set(inspect.signature(model_cls.forward).parameters)
    if "inputs_embeds" in forward_params:
        return
    original_forward = model_cls.forward

    def patched_forward(self, pixel_values=None, input_ids=None, **kwargs):
        language_model = getattr(self, "language_model", None)
        if pixel_values is None and language_model is not None:
            language_params = set(inspect.signature(language_model.forward).parameters)
            language_kwargs = {key: value for key, value in kwargs.items() if key in language_params}
            return language_model(input_ids=input_ids, **language_kwargs)
        filtered_kwargs = {key: value for key, value in kwargs.items() if key in forward_params}
        return original_forward(self, pixel_values=pixel_values, input_ids=input_ids, **filtered_kwargs)

    model_cls.forward = patched_forward


def patch_remote_model_class(model_cls: Any) -> None:
    if is_auto_class(model_cls):
        return

    original_init = model_cls.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        ensure_tied_weight_metadata(self)

    model_cls.__init__ = patched_init
    ensure_generation_api(model_cls)
    patch_text_only_forward(model_cls)


def prepare_quantized_model_for_lora(model: Any, use_gradient_checkpointing: bool) -> Any:
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model
