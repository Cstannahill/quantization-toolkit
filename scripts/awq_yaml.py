import argparse
import os
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier, AWQMapping

from quant_utils import load_yaml, resolve_common, apply_perf_defaults, filter_kwargs, deep_get

def build_ultrachat(tokenizer, name: str, split: str, seed: int, n_samples: int, max_len: int, num_proc: int = 1):
    ds = load_dataset(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(n_samples))

    # Build prompt text with the model's chat template (important for instruct models)
    ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})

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
        AWQMapping("re:.*input_layernorm", ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"]),
        AWQMapping("re:.*post_attention_layernorm", ["re:.*gate_proj", "re:.*up_proj"]),
        AWQMapping("re:.*up_proj", ["re:.*down_proj"]),
    ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/awq.yaml")
    ap.add_argument("--model", default=None, help="Override common.model")
    ap.add_argument("--out", default=None, help="Override common.out")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    apply_perf_defaults(cfg)
    common = resolve_common(cfg, cli_model=args.model, cli_out=args.out)

    os.makedirs(common["out"], exist_ok=True)

    tok_cfg = deep_get(cfg, "runtime.tokenizer", {}) or {}
    tokenizer = AutoTokenizer.from_pretrained(
        common["model"],
        use_fast=tok_cfg.get("use_fast", True),
        fix_mistral_regex=tok_cfg.get("fix_mistral_regex", True),
        trust_remote_code=deep_get(cfg, "runtime.trust_remote_code", True),
    )

    model = AutoModelForCausalLM.from_pretrained(
        common["model"],
        device_map=deep_get(cfg, "runtime.device_map", "auto"),
        dtype=deep_get(cfg, "runtime.dtype", "auto"),
        trust_remote_code=deep_get(cfg, "runtime.trust_remote_code", True),
        low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    ds_name = deep_get(cfg, "dataset.name", "HuggingFaceH4/ultrachat_200k")
    ds_split = deep_get(cfg, "dataset.split", "train_sft")
    seed = int(deep_get(cfg, "dataset.seed", 42))
    n_samples = int(deep_get(cfg, "dataset.samples", 256))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    num_proc = int(deep_get(cfg, "dataset.num_proc", 1))

    dataset = build_ultrachat(tokenizer, ds_name, ds_split, seed, n_samples, seq_len, num_proc=num_proc)

    awq_cfg = cfg.get("awq", {}) or {}
    mappings_mode = awq_cfg.get("mappings", "default")
    mappings = build_mappings(mappings_mode)

    modifier_kwargs: Dict[str, Any] = dict(
        mappings=mappings,
        ignore=awq_cfg.get("ignore", ["lm_head"]),
        scheme=awq_cfg.get("scheme", "W4A16_ASYM"),
        targets=awq_cfg.get("targets", ["Linear"]),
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
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)

    oneshot(**oneshot_kwargs)

    # Save compressed-tensors for vLLM-friendly load paths
    model.save_pretrained(common["out"], save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(common["out"])
    print(f"\n✅ Saved AWQ INT4 (W4A16) to: {common['out']}")

if __name__ == "__main__":
    main()

