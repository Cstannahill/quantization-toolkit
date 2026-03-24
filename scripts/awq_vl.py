import argparse
import os
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, AutoModel

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier, AWQMapping

from quant_utils import (
    load_yaml,
    resolve_common,
    apply_perf_defaults,
    filter_kwargs,
    deep_get,
)


def build_ultrachat(
    tokenizer,
    name: str,
    split: str,
    seed: int,
    n_samples: int,
    max_len: int,
    num_proc: int = 1,
):
    ds = load_dataset(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(n_samples))

    # Build prompt text with the model's chat template (important for instruct models)
    ds = ds.map(
        lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)}
    )

    ds = ds.remove_columns([c for c in ds.column_names if c != "text"])

    # Tokenize (no pre-padding)
    ds = ds.map(
        lambda x: tokenizer(
            x["text"],
            padding=False,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        ),
        remove_columns=["text"],
        num_proc=max(1, int(num_proc or 1)),
        desc="Tokenizing calibration set",
    )
    return ds


def build_mappings(mode: str) -> Optional[List[AWQMapping]]:
    if (mode or "default").lower() in ("none", "null", "off"):
        return None
    # Default mappings you already found robust across models
    return [
        AWQMapping(
            "re:.*input_layernorm", ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"]
        ),
        AWQMapping("re:.*post_attention_layernorm", ["re:.*gate_proj", "re:.*up_proj"]),
        AWQMapping("re:.*up_proj", ["re:.*down_proj"]),
    ]


def load_vl_model(model_path: str, runtime_cfg: Dict[str, Any]):
    """
    Load a vision-language model. Tries specific VL model classes first,
    then falls back to AutoModel.
    """
    device_map = runtime_cfg.get("device_map", "auto")
    dtype = runtime_cfg.get("dtype", "auto")
    trust_remote_code = runtime_cfg.get("trust_remote_code", True)

    # Try to detect if this is a VL model
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )

        # Check if it's a vision-language model
        is_vl_model = False
        if hasattr(config, "vision_config") or hasattr(config, "visual"):
            is_vl_model = True

        # Check model_type for VL models
        if hasattr(config, "model_type"):
            vl_model_types = [
                "qwen3_vl",
                "qwen2_vl",
                "llava",
                "llava_next",
                "paligemma",
                "idefics",
                "fuyu",
                "kosmos",
            ]
            if any(vl_type in config.model_type for vl_type in vl_model_types):
                is_vl_model = True

        if is_vl_model:
            print(
                f"Detected vision-language model: {config.model_type if hasattr(config, 'model_type') else 'unknown'}"
            )
            print("Loading with AutoModel (supports VL models)...")

            model = AutoModel.from_pretrained(
                model_path,
                device_map=device_map,
                dtype=dtype if dtype != "auto" else "auto",
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=True,
            )
        else:
            print("Detected text-only model, loading with AutoModelForCausalLM...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map=device_map,
                dtype=dtype if dtype != "auto" else "auto",
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=True,
            )
    except Exception as e:
        print(f"Error during model type detection: {e}")
        print("Falling back to AutoModel...")
        model = AutoModel.from_pretrained(
            model_path,
            device_map=device_map,
            dtype=dtype if dtype != "auto" else "auto",
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=True,
        )

    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/vlmodel.yaml")
    ap.add_argument("--model", default=None, help="Override common.model")
    ap.add_argument("--out", default=None, help="Override common.out")
    ap.add_argument(
        "--vl", action="store_true", help="Force vision-language model mode"
    )
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    apply_perf_defaults(cfg)
    common = resolve_common(cfg, cli_model=args.model, cli_out=args.out)

    os.makedirs(common["out"], exist_ok=True)

    tok_cfg = deep_get(cfg, "runtime.tokenizer", {}) or {}
    trust_remote_code = deep_get(cfg, "runtime.trust_remote_code", True)

    # First, check if this is a VL model
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(
            common["model"], trust_remote_code=trust_remote_code
        )
        is_vl_model = False

        if hasattr(config, "vision_config") or hasattr(config, "visual"):
            is_vl_model = True

        if hasattr(config, "model_type"):
            vl_model_types = [
                "qwen3_vl",
                "qwen2_vl",
                "llava",
                "llava_next",
                "paligemma",
                "idefics",
                "fuyu",
                "kosmos",
            ]
            if any(vl_type in config.model_type for vl_type in vl_model_types):
                is_vl_model = True
    except:
        is_vl_model = False

    # Load tokenizer and processor based on model type
    tokenizer = AutoTokenizer.from_pretrained(
        common["model"],
        use_fast=tok_cfg.get("use_fast", True),
        fix_mistral_regex=tok_cfg.get("fix_mistral_regex", True),
        trust_remote_code=trust_remote_code,
    )

    # For VL models, also load processor
    processor = None
    if is_vl_model:
        try:
            print("Loading processor for vision-language model...")
            processor = AutoProcessor.from_pretrained(
                common["model"],
                trust_remote_code=trust_remote_code,
            )
            print("✓ Processor loaded successfully")
        except Exception as e:
            print(f"⚠️  Could not load processor: {e}")
            print("   Continuing without processor (text-only calibration)")
            processor = None

    # Load model (VL-aware)
    runtime_cfg = deep_get(cfg, "runtime", {}) or {}
    model = load_vl_model(common["model"], runtime_cfg)

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    ds_name = deep_get(cfg, "dataset.name", "HuggingFaceH4/ultrachat_200k")
    ds_split = deep_get(cfg, "dataset.split", "train_sft")
    seed = int(deep_get(cfg, "dataset.seed", 42))
    n_samples = int(deep_get(cfg, "dataset.samples", 256))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    num_proc = int(deep_get(cfg, "dataset.num_proc", 1))

    dataset = build_ultrachat(
        tokenizer, ds_name, ds_split, seed, n_samples, seq_len, num_proc=num_proc
    )

    awq_cfg = cfg.get("awq", {}) or {}
    mappings_mode = awq_cfg.get("mappings", "default")
    mappings = build_mappings(mappings_mode)

    # For VL models, we want to ignore vision encoder components
    default_ignore = ["lm_head"]

    # Add vision encoder patterns to ignore list
    # This tells AWQ to NOT quantize the vision encoder
    vision_ignore_patterns = [
        "visual",  # For Qwen3-VL and similar
        "vision_model",  # For other VL models
        "vision_tower",  # For LLaVA-style models
        "mm_projector",  # Multimodal projector
        "image_encoder",  # Generic image encoder
        "video_encoder",  # Video encoder
    ]

    # Combine user-specified ignore patterns with vision patterns
    user_ignore = awq_cfg.get("ignore", [])
    if isinstance(user_ignore, str):
        user_ignore = [user_ignore]

    # Add vision patterns if this is a VL model
    all_ignore = list(set(default_ignore + user_ignore))

    # Check if user explicitly wants to quantize vision encoder
    quantize_vision = awq_cfg.get("quantize_vision", False)
    if not quantize_vision:
        all_ignore.extend(vision_ignore_patterns)
        print(
            f"\n🔧 Vision encoder will NOT be quantized (add 'quantize_vision: true' to config to enable)"
        )
    else:
        print(f"\n⚠️  Vision encoder WILL be quantized (may cause compatibility issues)")

    print(f"Ignore patterns: {all_ignore}")

    config_groups = awq_cfg.get("config_groups", None)
    group_size = awq_cfg.get("group_size", None)
    strategy = str(awq_cfg.get("strategy", "group")).lower()
    if config_groups is None and (group_size is not None or strategy != "group"):
        scheme_name = str(awq_cfg.get("scheme", "W4A16"))
        weights_cfg = {
            "num_bits": 4,
            "type": "int",
            "strategy": strategy,
        }
        if strategy == "group":
            weights_cfg["group_size"] = int(group_size or 128)
        config_groups = {
            "group_0": {
                "targets": awq_cfg.get("targets", ["Linear"]),
                "input_activations": None,
                "output_activations": None,
                "weights": weights_cfg,
            }
        }

    modifier_kwargs: Dict[str, Any] = dict(
        mappings=mappings,
        ignore=all_ignore,
        scheme=(
            None if config_groups is not None else awq_cfg.get("scheme", "W4A16_ASYM")
        ),
        targets=awq_cfg.get("targets", ["Linear"]),
        config_groups=config_groups,
        n_grid=int(awq_cfg.get("n_grid", 8)),
        offload_device=("cpu" if bool(awq_cfg.get("cpu_offload", False)) else None),
    )
    modifier_kwargs = filter_kwargs(AWQModifier, modifier_kwargs)
    recipe = [AWQModifier(**modifier_kwargs)]

    oneshot_kwargs = dict(
        model=model,
        dataset=dataset,
        recipe=recipe,
        output_dir=common["out"],
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        pad_to_max_length=False,  # huge speed + memory win
        batch_size=int(awq_cfg.get("batch_size", 4)),
    )

    # Add processor if we have one (for VL models)
    if processor is not None:
        oneshot_kwargs["processor"] = processor
        print("✓ Using processor for calibration")

    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)

    print(f"\n🚀 Starting AWQ quantization...")
    print(f"   Model: {common['model']}")
    print(f"   Scheme: {awq_cfg.get('scheme', 'W4A16_ASYM')}")
    print(f"   Calibration samples: {n_samples}")
    print(f"   Output: {common['out']}\n")

    oneshot(**oneshot_kwargs)

    # Save compressed-tensors for vLLM-friendly load paths
    save_dtype = runtime_cfg.get("dtype", None)
    if save_dtype in ("float16", "fp16", torch.float16):
        if hasattr(model, "config"):
            model.config.torch_dtype = torch.float16
            model.config.dtype = "float16"
    print(f"\n💾 Saving quantized model...")
    model.save_pretrained(common["out"], save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(common["out"])

    print(f"\n✅ Saved AWQ INT4 (W4A16) to: {common['out']}")
    print(
        f"\n📝 Note: Vision encoder was {'QUANTIZED' if quantize_vision else 'NOT quantized'}"
    )
    print(
        f"   This model can now be loaded with vLLM using --quantization compressed-tensors"
    )


if __name__ == "__main__":
    main()

