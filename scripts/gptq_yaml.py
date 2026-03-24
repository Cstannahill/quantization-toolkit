import argparse
import os
from typing import Any, Dict

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

from quant_utils import load_yaml, resolve_common, apply_perf_defaults, filter_kwargs, deep_get

def build_ultrachat(tokenizer, name: str, split: str, seed: int, n_samples: int, max_len: int, num_proc: int = 1):
    ds = load_dataset(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(n_samples))
    ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})
    ds = ds.remove_columns([c for c in ds.column_names if c != "text"])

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to configs/gptq.yaml")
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

    n_samples = int(deep_get(cfg, "dataset.samples", 256))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    seed = int(deep_get(cfg, "dataset.seed", 42))
    num_proc = int(deep_get(cfg, "dataset.num_proc", 1))
    ds_name = deep_get(cfg, "dataset.name", "HuggingFaceH4/ultrachat_200k")
    ds_split = deep_get(cfg, "dataset.split", "train_sft")

    dataset = build_ultrachat(tokenizer, ds_name, ds_split, seed, n_samples, seq_len, num_proc=num_proc)

    gcfg = cfg.get("gptq", {}) or {}
    modifier_kwargs: Dict[str, Any] = dict(
        scheme=gcfg.get("scheme", "W4A16"),
        targets=gcfg.get("targets", ["Linear"]),
        ignore=gcfg.get("ignore", ["lm_head"]),
        block_size=gcfg.get("block_size", 128),
        damp_percent=gcfg.get("damp_percent", 0.01),
        act_order=gcfg.get("act_order", True),
    )
    modifier_kwargs = filter_kwargs(GPTQModifier, modifier_kwargs)
    recipe = [GPTQModifier(**modifier_kwargs)]

    ocfg = cfg.get("oneshot", {}) or {}
    oneshot_kwargs = dict(
        model=model,
        dataset=dataset,
        recipe=recipe,
        output_dir=common["out"],
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        pad_to_max_length=bool(ocfg.get("pad_to_max_length", False)),
        batch_size=int(ocfg.get("batch_size", 2)),
    )
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)
    oneshot(**oneshot_kwargs)

    model.save_pretrained(common["out"], save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(common["out"])
    print(f"\n✅ Saved GPTQ INT4 (W4A16) to: {common['out']}")

if __name__ == "__main__":
    main()

