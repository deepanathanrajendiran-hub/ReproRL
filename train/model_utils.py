"""Architecture-agnostic model loading, LoRA targeting, and hidden-state slicing helpers.

Supports both pure causal LMs (`Qwen2ForCausalLM`, `Qwen3ForCausalLM`) and natively multimodal
text+vision conditional generation models (`Qwen3_5ForConditionalGeneration`), ensuring:
  - Vision towers are frozen and strictly excluded from LoRA adaptation.
  - Text backbone + `lm_head` are resolved cleanly for VRAM-saving assistant-only logit slicing.
  - Hybrid attention / Gated DeltaNet linear layers are reported transparently before training starts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

VISION_MODULE_SUBSTRINGS = ("visual", "vision_tower", "vision_model", "merger", "multi_modal_projector")
VISION_EXCLUDE_REGEX = r".*(visual|vision_tower|vision_model|merger|multi_modal_projector).*"

STANDARD_LORA_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

LINEAR_ATTN_LORA_MODULES = [
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]


def is_multimodal_config(cfg: Any) -> bool:
    return hasattr(cfg, "vision_config")


def build_vllm_kwargs(
    model_name: str,
    *,
    max_model_len: int,
    gpu_memory_utilization: float,
    enable_prefix_caching: bool = True,
    enable_sleep_mode: bool = False,
    enable_lora: bool = False,
    max_lora_rank: int = 32,
    max_loras: int = 2,
) -> Dict[str, Any]:
    """Construct vLLM `LLM(...)` kwargs with automatic text-only mode for VLM checkpoints (Qwen3.5)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name)
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "dtype": "bfloat16",
        "enable_prefix_caching": enable_prefix_caching,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "enforce_eager": True,
    }
    if enable_sleep_mode:
        kwargs["enable_sleep_mode"] = True
    if enable_lora:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = max_lora_rank
        kwargs["max_loras"] = max_loras
    if is_multimodal_config(cfg):
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return kwargs


def load_trainable_model(model_name: str, *, device_map: Optional[Dict[str, Any]] = None) -> Any:
    """Load bf16 model for LoRA training, supporting both CausalLM and Qwen3.5 VLM checkpoints."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_name)
    dmap = device_map if device_map is not None else {"": 0}
    if is_multimodal_config(cfg):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=dmap,
        )
        # Freeze vision tower parameters completely
        for name, param in model.named_parameters():
            if any(v in name for v in VISION_MODULE_SUBSTRINGS):
                param.requires_grad = False
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=dmap,
        )

    model.config.use_cache = False
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def get_backbone_and_lm_head(model: Any) -> Tuple[Any, Any]:
    """Return `(text_backbone, lm_head)` for both PEFT-wrapped and plain Qwen2.5/Qwen3/Qwen3.5 models."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = getattr(unwrapped, "lm_head", None)
    if lm_head is None and hasattr(unwrapped, "get_output_embeddings"):
        lm_head = unwrapped.get_output_embeddings()
    if lm_head is None:
        raise AttributeError(f"Could not locate lm_head on {type(unwrapped).__name__}")

    inner = getattr(unwrapped, "model", unwrapped)
    if hasattr(inner, "language_model"):
        backbone = inner.language_model
    elif hasattr(unwrapped, "language_model"):
        lm = unwrapped.language_model
        backbone = getattr(lm, "model", lm)
    else:
        backbone = inner
    return backbone, lm_head


def compute_assistant_logits(model: Any, input_ids: Any, mask_bool: Any) -> Any:
    """Run text backbone and slice hidden states strictly at assistant positions BEFORE `lm_head` + fp32."""
    backbone, lm_head = get_backbone_and_lm_head(model)
    out = backbone(input_ids=input_ids, use_cache=False)
    hidden = out.last_hidden_state[0, mask_bool, :]
    return lm_head(hidden).float()


def inspect_text_linear_modules(base_model: Any) -> Dict[str, int]:
    """Count all `nn.Linear` leaf names in the text backbone (excluding vision tower and lm_head)."""
    import torch.nn as nn

    counts: Counter[str] = Counter()
    for name, mod in base_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(v in name for v in VISION_MODULE_SUBSTRINGS):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head":
            continue
        counts[leaf] += 1
    return dict(sorted(counts.items()))


def build_lora_config(
    base_model: Any,
    *,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    include_linear_attn: bool = False,
) -> Any:
    """Build a text-only `LoraConfig` that never attaches adapters to vision modules."""
    from peft import LoraConfig

    linear_counts = inspect_text_linear_modules(base_model)
    desired = list(STANDARD_LORA_MODULES)
    if include_linear_attn:
        desired.extend(LINEAR_ATTN_LORA_MODULES)
    targets = [m for m in desired if m in linear_counts]
    if not targets:
        raise RuntimeError(f"None of {desired} found in text linear modules: {linear_counts}")

    kwargs: Dict[str, Any] = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": targets,
    }
    if is_multimodal_config(base_model.config):
        kwargs["exclude_modules"] = VISION_EXCLUDE_REGEX
    return LoraConfig(**kwargs)


def assert_text_only_lora(peft_model: Any) -> Dict[str, int]:
    """Hard-assert zero trainable vision parameters and summarize LoRA attachment counts per module leaf."""
    attached: Counter[str] = Counter()
    for name, param in peft_model.named_parameters():
        if not param.requires_grad:
            continue
        if any(v in name for v in VISION_MODULE_SUBSTRINGS):
            raise RuntimeError(f"Vision parameter unexpectedly trainable under LoRA: {name}")
        if "lora_A" in name:
            parts = name.split(".")
            # ...<leaf>.lora_A.default.weight
            try:
                idx = parts.index("lora_A")
                attached[parts[idx - 1]] += 1
            except ValueError:
                attached["other"] += 1
    return dict(sorted(attached.items()))
