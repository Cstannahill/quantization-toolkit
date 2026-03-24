import argparse
import os
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_round.calib_dataset import get_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier

from quant_utils import load_yaml, resolve_common, apply_perf_defaults, filter_kwargs, deep_get

def build_modifier(cfg: Dict[str, Any]) -> AutoRoundModifier:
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/autoround.yaml")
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

    n_samples = int(deep_get(cfg, "dataset.samples", 128))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    shuffle = bool(deep_get(cfg, "autoround.shuffle", False))

    # AutoRound helper dataset (fast + good default)
    ds = get_dataset(tokenizer=tokenizer, seqlen=seq_len, nsamples=n_samples)

    recipe = build_modifier(cfg)

    oneshot_kwargs = dict(
        model=model,
        dataset=ds,
        recipe=recipe,
        output_dir=common["out"],
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        shuffle_calibration_samples=shuffle,
    )
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)
    oneshot(**oneshot_kwargs)

    model.save_pretrained(common["out"], save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(common["out"])
    gs = deep_get(cfg, "autoround.group_size", 128)
    print(f"\n✅ Saved AutoRound INT4 (W4A16, group={gs}) to: {common['out']}")

if __name__ == "__main__":
    main()

