"""scripts/quant_vlm.py

VLM -> LM-only AutoRound quantization with Automatic Stitching.
Includes Aggressive Identity Masking to bypass AutoRound MLLM crashes.
"""

import argparse
import os
import shutil
import glob
import json
import gc
from typing import Any, Dict

import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file, save_file

from auto_round.calib_dataset import get_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier

from quant_utils import (
    load_yaml,
    resolve_common,
    apply_perf_defaults,
    filter_kwargs,
    deep_get,
)
from model_loader import load_vlm_or_llm, get_language_submodule


def build_modifier(cfg: Dict[str, Any]) -> AutoRoundModifier:
    """Build the AutoRound modifier."""
    ar = cfg.get("autoround", {}) or {}
    group_size = int(ar.get("group_size", 128))

    candidate_kwargs = {
        "iters": int(ar.get("iters", 80)),
        "batch_size": int(ar.get("batch_size", 4)),
        "enable_torch_compile": bool(ar.get("enable_torch_compile", False)),
        "ignore": ar.get("ignore", ["lm_head"]),
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": group_size,
                },
            }
        },
    }

    device_ids = ar.get("device_ids", None)
    if device_ids is not None:
        candidate_kwargs["device_ids"] = device_ids

    safe_kwargs = filter_kwargs(AutoRoundModifier, candidate_kwargs)
    return AutoRoundModifier(**safe_kwargs)


def stitch_vlm(
    base_model_path: str, quantized_lm_path: str, output_path: str, lm_attr_name: str
):
    """
    Reconstructs the full VLM by merging:
    1. Vision weights (FP16/BF16) from Base Model.
    2. Text weights (INT4) from Quantized LM.
    3. Merged Configuration.
    """
    print(f"\n[Stitch] Starting VLM reconstruction...")
    print(f"[Stitch] Base: {base_model_path}")
    print(f"[Stitch] LM (Quant): {quantized_lm_path}")
    print(f"[Stitch] Output: {output_path}")

    os.makedirs(output_path, exist_ok=True)

    # 1. Copy auxiliary files (skip weights)
    for filename in os.listdir(base_model_path):
        src = os.path.join(base_model_path, filename)
        if os.path.isfile(src) and not filename.endswith(
            (".safetensors", ".bin", ".pt", ".pth")
        ):
            shutil.copy2(src, os.path.join(output_path, filename))

    # 2. Load Quantized LM Weights
    q_state_dict = {}
    q_files = glob.glob(os.path.join(quantized_lm_path, "*.safetensors"))
    for f in q_files:
        q_state_dict.update(load_file(f))
    print(f"[Stitch] Loaded {len(q_state_dict)} quantized tensors.")

    # 3. Load Base Model Weights
    base_state_dict = {}
    base_files = glob.glob(os.path.join(base_model_path, "*.safetensors"))
    for f in base_files:
        base_state_dict.update(load_file(f))
    print(f"[Stitch] Loaded {len(base_state_dict)} base tensors.")

    # 4. Merge Weights
    final_state_dict = {}

    # Ensure prefix (e.g., 'model.') is correct
    prefix = lm_attr_name + "." if lm_attr_name else ""

    quantized_keys_mapped = set()
    for q_key in q_state_dict.keys():
        # Handle case where q_key might already have the prefix if not stripped correctly
        if prefix and q_key.startswith(prefix):
            full_key = q_key
        else:
            full_key = prefix + q_key

        quantized_keys_mapped.add(full_key)
        final_state_dict[full_key] = q_state_dict[q_key]

    for base_key, base_tensor in base_state_dict.items():
        if base_key in quantized_keys_mapped:
            continue
        final_state_dict[base_key] = base_tensor

    print(f"[Stitch] Merged state dict has {len(final_state_dict)} tensors.")

    # 5. Save Merged Weights
    save_file(final_state_dict, os.path.join(output_path, "model.safetensors"))

    # 6. Merge Configs
    base_config_path = os.path.join(output_path, "config.json")
    lm_config_path = os.path.join(quantized_lm_path, "config.json")

    if os.path.exists(base_config_path) and os.path.exists(lm_config_path):
        with open(base_config_path, "r") as f:
            base_cfg = json.load(f)
        with open(lm_config_path, "r") as f:
            lm_cfg = json.load(f)

        # Inject quantization config
        if "quantization_config" in lm_cfg:
            base_cfg["quantization_config"] = lm_cfg["quantization_config"]

        # Write back
        with open(base_config_path, "w") as f:
            json.dump(base_cfg, f, indent=2)

    print(f"✅ [Stitch] Complete. Full VLM saved to: {output_path}")


class IdentityMask:
    """Context manager to aggressively hide VLM identity from AutoRound."""

    def __init__(self, model):
        self.model = model
        self.original_model_type = getattr(model.config, "model_type", None)
        self.original_archs = getattr(model.config, "architectures", None)
        self.original_class_name = model.__class__.__name__
        self.hidden_keys = {}

    def __enter__(self):
        # 1. Spoof Config Model Type
        print(f"[Mask] Spoofing model_type: '{self.original_model_type}' -> 'qwen2'")
        self.model.config.model_type = "qwen2"

        # 2. Spoof Architectures
        if self.original_archs:
            print(
                f"[Mask] Spoofing architectures: {self.original_archs} -> ['Qwen2ForCausalLM']"
            )
            self.model.config.architectures = ["Qwen2ForCausalLM"]

        # 3. Hide Vision Attributes from Config
        # AutoRound might check hasattr(config, "vision_config")
        for key in ["vision_config", "visual", "image_token_id", "video_token_id"]:
            if hasattr(self.model.config, key):
                self.hidden_keys[key] = getattr(self.model.config, key)
                delattr(self.model.config, key)

        # 4. Spoof Class Name (The Nuclear Option)
        # AutoRound often checks class name strings for "VL" or "Visual"
        if "VL" in self.original_class_name:
            print(
                f"[Mask] Spoofing class name: '{self.original_class_name}' -> 'Qwen2ForCausalLM'"
            )
            self.model.__class__.__name__ = "Qwen2ForCausalLM"

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore everything
        print("[Mask] Restoring original identity...")
        self.model.config.model_type = self.original_model_type
        if self.original_archs:
            self.model.config.architectures = self.original_archs

        for key, val in self.hidden_keys.items():
            setattr(self.model.config, key, val)

        self.model.__class__.__name__ = self.original_class_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to vlmodel.yaml")
    ap.add_argument("--model", default=None, help="Override common.model")
    ap.add_argument("--out", default=None, help="Override common.out")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    apply_perf_defaults(cfg)
    common = resolve_common(cfg, cli_model=args.model, cli_out=args.out)

    final_out_dir = common["out"]
    temp_lm_dir = os.path.join(final_out_dir, "temp_lm_quantized")

    if os.path.exists(temp_lm_dir):
        shutil.rmtree(temp_lm_dir)
    os.makedirs(temp_lm_dir, exist_ok=True)

    trust_remote = bool(deep_get(cfg, "runtime.trust_remote_code", True))
    device_map = deep_get(cfg, "runtime.device_map", "auto")
    dtype = deep_get(cfg, "runtime.dtype", "auto")

    # 1. Setup Tokenizer
    tok_cfg = deep_get(cfg, "runtime.tokenizer", {}) or {}
    tokenizer = AutoTokenizer.from_pretrained(
        common["model"],
        use_fast=tok_cfg.get("use_fast", True),
        trust_remote_code=trust_remote,
    )

    # 2. Load Model (VLM)
    print(f"Loading VLM: {common['model']}...")
    model, _processor, is_vlm = load_vlm_or_llm(
        common["model"],
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote,
        low_cpu_mem_usage=True,
        load_processor=False,
    )

    if not is_vlm:
        lm = model
        lm_attr_name = ""
    else:
        lm, lm_attr_name = get_language_submodule(model)
        print(f"[vlm] Extracted submodule '{lm_attr_name}' for quantization.")

    # 3. Calibration Data
    n_samples = int(deep_get(cfg, "dataset.samples", 128))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    shuffle = bool(deep_get(cfg, "autoround.shuffle", False))

    ds = get_dataset(tokenizer=tokenizer, seqlen=seq_len, nsamples=n_samples)

    # Fix name_or_path for AutoRound internals
    if not getattr(lm, "name_or_path", None):
        setattr(lm, "name_or_path", common["model"])

    recipe = build_modifier(cfg)
    oneshot_kwargs = dict(
        model=lm,
        dataset=ds,
        recipe=recipe,
        output_dir=temp_lm_dir,
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        shuffle_calibration_samples=shuffle,
        processor=tokenizer,
    )
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)

    print("\nStarting AutoRound quantization on LM submodule...")

    # 4. RUN WITH IDENTITY MASKING
    # This prevents AutoRound from seeing "VL" and triggering MLLM mode
    with IdentityMask(lm):
        oneshot(**oneshot_kwargs)

    # Save LM-specific artifacts to temp
    lm.save_pretrained(temp_lm_dir, save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(temp_lm_dir)

    # Clean memory
    del model
    del lm
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Stitch VLM
    stitch_vlm(
        base_model_path=common["model"],
        quantized_lm_path=temp_lm_dir,
        output_path=final_out_dir,
        lm_attr_name=lm_attr_name,
    )

    print(f"Cleaning up {temp_lm_dir}...")
    shutil.rmtree(temp_lm_dir)

    print(f"\n✅ SUCCESS. VLM (Vision+Quantized Text) saved to: {final_out_dir}")


if __name__ == "__main__":
    main()
