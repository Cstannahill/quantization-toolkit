"""scripts/model_loader.py

VLM-safe loader + language-submodule extractor.

This is intentionally minimal and stable:
- DOES NOT require torchvision or AutoProcessor unless you explicitly request it.
- Returns a tuple matching what your quant_vlm script expects.
- Provides get_language_submodule() for Qwen3-VL style models.

Return signature:
    load_vlm_or_llm(...) -> (model, processor_or_none, is_vlm)

For LM-only quantization you should call with load_processor=False and pass
processor=tokenizer into llmcompressor.oneshot(...).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from transformers import AutoConfig


def _is_vlm_config(cfg) -> bool:
    # Heuristic is fine here; we only need to decide which AutoModel class to try.
    name = cfg.__class__.__name__.lower()
    if any(k in name for k in ("vl", "vision", "multimodal", "image", "vision2seq")):
        return True
    if hasattr(cfg, "vision_config") or hasattr(cfg, "vision"):
        return True
    if hasattr(cfg, "text_config") or hasattr(cfg, "language_config"):
        return True
    return False


def load_vlm_or_llm(
    pretrained: str,
    *,
    device_map: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = True,
    low_cpu_mem_usage: bool = True,
    load_processor: bool = False,
) -> Tuple[Any, Optional[Any], bool]:
    """Load either a VLM or an LLM.

    IMPORTANT:
      - We avoid AutoProcessor unless load_processor=True because it can pull in
        torchvision/video processors.
      - For VLMs we try AutoModelForImageTextToText first (newer), then fall back.
    """

    cfg = AutoConfig.from_pretrained(pretrained, trust_remote_code=trust_remote_code)
    is_vlm = _is_vlm_config(cfg)

    processor = None
    if load_processor:
        try:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                pretrained, trust_remote_code=trust_remote_code
            )
        except Exception:
            processor = None

    if is_vlm:
        model = None
        # Newer naming
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                pretrained,
                device_map=device_map,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=low_cpu_mem_usage,
            )
        except Exception:
            # Older
            from transformers import AutoModelForVision2Seq

            model = AutoModelForVision2Seq.from_pretrained(
                pretrained,
                device_map=device_map,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=low_cpu_mem_usage,
            )
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            pretrained,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=low_cpu_mem_usage,
        )

    try:
        model.eval()
    except Exception:
        pass

    try:
        if hasattr(model, "config"):
            model.config.use_cache = False
    except Exception:
        pass

    return model, processor, is_vlm


def get_language_submodule(vlm) -> Tuple[Any, str]:
    """Return (language_module, attribute_name).

    Qwen3-VL commonly uses `language_model`.
    """

    candidates = [
        "language_model",
        "text_model",
        "language",
        "lm",
        "llm",
        "model",  # sometimes the LM is nested here
    ]

    for name in candidates:
        if hasattr(vlm, name):
            return getattr(vlm, name), name

    # Fallback: first-level child scan
    for name, mod in getattr(vlm, "named_children", lambda: [])():
        cls = mod.__class__.__name__.lower()
        if any(k in cls for k in ("causallm", "forcausallm", "llama", "qwen")):
            return mod, name

    raise RuntimeError(
        "Could not locate language submodule on this VLM. "
        "Tried common names and child modules."
    )
