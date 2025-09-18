"""Utility functions for model."""

from typing import Optional

from peft import LoraConfig, inject_adapter_in_model


def add_lora_to_model(model, target_modules, lora_rank, lora_alpha=None, upcast_dtype=None):
    if lora_alpha is None:
        lora_alpha = lora_rank
    lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules)
    model = inject_adapter_in_model(lora_config, model)
    if upcast_dtype is not None:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.to(upcast_dtype)
    return model


def mapping_lora_state_dict(state_dict):
    new_state_dict = {}
    for key, value in state_dict.items():
        if "lora_A.weight" in key or "lora_B.weight" in key:
            new_key = key.replace("lora_A.weight", "lora_A.default.weight").replace(
                "lora_B.weight", "lora_B.default.weight"
            )
            new_state_dict[new_key] = value
        elif "lora_A.default.weight" in key or "lora_B.default.weight" in key:
            new_state_dict[key] = value
    return new_state_dict


def remove_prefix_state_dict(state_dict, remove_prefix: Optional[str] = "pipe.dit."):
    if remove_prefix is not None:
        state_dict_ = {}
        for name, param in state_dict.items():
            if name.startswith(remove_prefix):
                name = name[len(remove_prefix) :]
            state_dict_[name] = param
        state_dict = state_dict_
    return state_dict
