"""scripts/quant_vlm_awq.py

VLM -> LM-only AWQ (INT4) quantization with automatic stitching.

What this script does:
1) Loads a Vision-Language model (VLM) OR a plain LLM.
2) If it's a VLM, extracts the *language* submodule only and AWQ-quantizes that.
3) Saves the quantized LM to a temp folder.
4) Stitches the original vision weights + quantized LM weights back into a full VLM folder.

This is a drop-in replacement for the previous AutoRound-based VLM quant script,
but now uses llmcompressor's AWQModifier (same setup you use in awq_yaml.py).
"""

import argparse
import os
import shutil
import glob
import json
import gc
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoProcessor
from safetensors.torch import load_file, save_file

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier, AWQMapping

from quant_utils import (
    load_yaml,
    resolve_common,
    apply_perf_defaults,
    filter_kwargs,
    deep_get,
)
from model_loader import load_vlm_or_llm, get_language_submodule


def build_ultrachat(
    tokenizer,
    name: str,
    split: str,
    seed: int,
    n_samples: int,
    max_len: int,
    num_proc: int = 1,
):
    """
    Builds a calibration dataset from an UltraChat-like dataset (expects a `messages` column).
    This is directly adapted from awq_yaml.py.
    """
    ds = load_dataset(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(n_samples))

    def to_text(x):
        # UltraChat has x["messages"] as list[{"role","content"}]
        msgs = x.get("messages")
        if msgs is not None and hasattr(tokenizer, "apply_chat_template"):
            return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}
        # Fallbacks: some datasets expose `text` already
        if "text" in x and isinstance(x["text"], str):
            return {"text": x["text"]}
        # Last resort: stringify
        return {"text": str(x)}

    ds = ds.map(to_text)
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
    """
    AWQ layer-group mappings.
    Directly adapted from awq_yaml.py.
    """
    if (mode or "default").lower() in ("none", "null", "off"):
        return None

    # Default mappings found robust across many transformer LMs
    return [
        AWQMapping(
            "re:.*input_layernorm", ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"]
        ),
        AWQMapping("re:.*post_attention_layernorm", ["re:.*gate_proj", "re:.*up_proj"]),
        AWQMapping("re:.*up_proj", ["re:.*down_proj"]),
    ]


def build_awq_recipe(cfg: Dict[str, Any]) -> List[AWQModifier]:
    """Build the AWQ recipe (list of modifiers) from YAML."""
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
    return [AWQModifier(**modifier_kwargs)]


def _infer_lm_prefix_from_base_keys(base_keys: List[str], lm_attr_name: str) -> str:
    """
    Infer the prefix used by the LM submodule in the *base model* state_dict keys.

    Examples:
      - "language_model."                         (common)
      - "model.language_model."                   (common for wrapper models)
      - "module.model.language_model."            (DDP-ish checkpoints)
    """
    marker = (lm_attr_name + ".") if lm_attr_name else ""
    if not marker:
        return ""

    # Collect prefixes that end exactly at "...<lm_attr_name>."
    prefixes: List[str] = []
    for k in base_keys:
        idx = k.find(marker)
        if idx != -1:
            prefixes.append(k[: idx + len(marker)])

    if not prefixes:
        return marker  # best guess fallback

    # Choose the most common prefix (mode). If tie, choose the shortest.
    from collections import Counter

    c = Counter(prefixes)
    most_common = c.most_common()
    best_count = most_common[0][1]
    best = [p for p, cnt in most_common if cnt == best_count]
    best.sort(key=len)
    return best[0]


def _choose_key_mapping(
    base_keys: set, q_keys: List[str], lm_prefix_in_base: str, lm_attr_name: str
):
    """
    Choose the best mapping strategy (how to turn quantized LM keys into base-model keys)
    by maximizing overlap with base_keys.
    """

    def strip_prefix(s: str, pfx: str) -> str:
        return s[len(pfx) :] if pfx and s.startswith(pfx) else s

    strategies = []

    # 1) identity
    strategies.append(("identity", lambda k: k))

    # 2) add inferred base prefix (avoid double-add)
    if lm_prefix_in_base:
        strategies.append(
            (
                f"add_base_prefix({lm_prefix_in_base})",
                lambda k, p=lm_prefix_in_base: k if k.startswith(p) else (p + k),
            )
        )

        # 3) strip common leading prefixes before adding base prefix
        common_strips = [
            lm_attr_name + ".",  # "language_model."
            "model.",  # "model."
            "module.",  # "module."
            "module.model.",  # "module.model."
            "base_model.",  # some wrappers
            "base_model.model.",  # some wrappers
        ]
        # Also strip the "model." that exists *inside* the LM, if present
        # (standalone LMs often start with "model.")
        for sp in common_strips:
            strategies.append(
                (
                    f"strip({sp})+add_base_prefix",
                    lambda k, sp=sp, p=lm_prefix_in_base: p + strip_prefix(k, sp),
                )
            )

        # 4) strip "model.<lm_attr_name>." (double-nesting artifacts) then add
        dbl = f"model.{lm_attr_name}."
        strategies.append(
            (
                f"strip({dbl})+add_base_prefix",
                lambda k, sp=dbl, p=lm_prefix_in_base: p + strip_prefix(k, sp),
            )
        )

    def score(fn):
        return sum(1 for k in q_keys if fn(k) in base_keys)

    scored = [(name, fn, score(fn)) for name, fn in strategies]
    scored.sort(key=lambda x: x[2], reverse=True)
    best_name, best_fn, best_score = scored[0]

    return best_name, best_fn, best_score, scored


def stitch_vlm(
    base_model_path: str, quantized_lm_path: str, output_path: str, lm_attr_name: str
):
    """
    Reconstruct the full VLM by *replacing* the LM tensors in the base state_dict
    with the quantized LM tensors (and leaving all vision tensors untouched).

    IMPORTANT:
      - We pick a key-mapping strategy automatically to avoid accidental duplication
        (which is what causes your output to become larger than the original).
      - We also avoid copying shard index files that no longer apply.
    """
    print(f"\n[Stitch] Starting VLM reconstruction...")
    print(f"[Stitch] Base: {base_model_path}")
    print(f"[Stitch] LM (Quant): {quantized_lm_path}")
    print(f"[Stitch] Output: {output_path}")

    os.makedirs(output_path, exist_ok=True)

    # 1) Copy auxiliary files (skip weights + skip shard index files)
    for filename in os.listdir(base_model_path):
        src = os.path.join(base_model_path, filename)
        if not os.path.isfile(src):
            continue
        if filename.endswith((".safetensors", ".bin", ".pt", ".pth")):
            continue
        if filename.endswith(".index.json"):
            # base shard index is invalid once we write a new combined checkpoint
            continue
        shutil.copy2(src, os.path.join(output_path, filename))

    # Also bring along any *quantization-related* aux files produced by the LM quantization step
    # (these are typically small JSON files; we skip tokenizer/config collisions).
    for filename in os.listdir(quantized_lm_path):
        src = os.path.join(quantized_lm_path, filename)
        if not os.path.isfile(src):
            continue
        if filename.endswith((".safetensors", ".bin", ".pt", ".pth")):
            continue
        if filename.endswith(".index.json"):
            continue
        dst = os.path.join(output_path, filename)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    # 2) Load Quantized LM weights
    q_state_dict: Dict[str, torch.Tensor] = {}
    q_files = glob.glob(os.path.join(quantized_lm_path, "*.safetensors"))
    if not q_files:
        raise RuntimeError(
            f"No .safetensors found in quantized LM dir: {quantized_lm_path}"
        )
    for f in q_files:
        q_state_dict.update(load_file(f))
    q_keys = list(q_state_dict.keys())
    print(
        f"[Stitch] Loaded {len(q_state_dict)} quantized tensors from {len(q_files)} file(s)."
    )

    # 3) Load Base weights (all shards)
    base_state_dict: Dict[str, torch.Tensor] = {}
    base_files = glob.glob(os.path.join(base_model_path, "*.safetensors"))
    if not base_files:
        raise RuntimeError(
            f"No .safetensors found in base model dir: {base_model_path}"
        )
    for f in base_files:
        base_state_dict.update(load_file(f))
    base_keys = set(base_state_dict.keys())
    print(
        f"[Stitch] Loaded {len(base_state_dict)} base tensors from {len(base_files)} file(s)."
    )

    # 4) Infer how LM appears inside base keys, then choose mapping with max overlap
    lm_prefix_in_base = _infer_lm_prefix_from_base_keys(list(base_keys), lm_attr_name)
    best_name, map_key, best_score, scored = _choose_key_mapping(
        base_keys=base_keys,
        q_keys=q_keys,
        lm_prefix_in_base=lm_prefix_in_base,
        lm_attr_name=lm_attr_name,
    )

    # If overlap is tiny, you'd be duplicating weights. Stop early with a clear error.
    if best_score == 0:
        # Show a few hints
        sample_base = [
            k for k in list(base_keys) if lm_attr_name and (lm_attr_name + ".") in k
        ][:5]
        sample_q = q_keys[:5]
        raise RuntimeError(
            "[Stitch] Could not map quantized LM keys onto base-model keys (overlap=0).\n"
            f"  lm_attr_name={lm_attr_name!r}\n"
            f"  inferred lm_prefix_in_base={lm_prefix_in_base!r}\n"
            f"  tried strategies (top 5): {[ (n,s) for (n,_,s) in scored[:5] ]}\n"
            f"  sample base keys containing '{lm_attr_name}.': {sample_base}\n"
            f"  sample quant keys: {sample_q}\n"
            "This would duplicate weights and inflate checkpoint size, so we abort."
        )

    print(
        f"[Stitch] Key mapping strategy: {best_name}  (overlap={best_score}/{len(q_keys)})"
    )

    # 5) Merge: start from base, then replace only keys that successfully map
    final_state_dict: Dict[str, torch.Tensor] = dict(base_state_dict)

    replaced = 0
    added = 0
    dropped = 0

    # Guard prefix: only allow *new* tensors that live under the LM namespace.
    # This keeps required AWQ tensors (scales/zero-points/etc.) while preventing accidental
    # duplication of unrelated base tensors.
    lm_guard_prefix = lm_prefix_in_base or (
        (lm_attr_name + ".") if lm_attr_name else ""
    )

    base_lm_key_count = 0
    if lm_guard_prefix:
        base_lm_key_count = sum(1 for k in base_keys if k.startswith(lm_guard_prefix))

    for q_key, q_tensor in q_state_dict.items():
        mapped = map_key(q_key)

        if mapped in base_keys:
            # Replace the original FP16/BF16 tensor
            final_state_dict[mapped] = q_tensor
            replaced += 1
            continue

        # Many AWQ formats add *new* tensors that won't exist in the base checkpoint
        # (e.g., per-group scales/zero-points). We MUST keep those, but only if they
        # land under the LM namespace.
        if lm_guard_prefix and mapped.startswith(lm_guard_prefix):
            final_state_dict[mapped] = q_tensor
            added += 1
            continue

        # Fallback: if the original key already lives under the LM namespace, keep it.
        if lm_guard_prefix and q_key.startswith(lm_guard_prefix):
            final_state_dict[q_key] = q_tensor
            added += 1
            continue

        dropped += 1

    print(f"[Stitch] Replaced {replaced} base tensors with quantized tensors.")
    if added:
        print(
            f"[Stitch] Added {added} new quant tensors (scales/zeros/etc.) under LM namespace."
        )
    if dropped:
        print(
            f"[Stitch] Dropped {dropped} quant tensors outside LM namespace (likely mapping noise)."
        )

    # Sanity check: if we barely replaced anything, you probably have a bad mapping
    if base_lm_key_count and replaced < max(32, int(0.10 * base_lm_key_count)):
        print(
            f"[Stitch] WARNING: only replaced {replaced} / {base_lm_key_count} base LM tensors. "
            "If your output checkpoint is unexpectedly large or loads incorrectly, "
            "print a few base/quant key samples and refine the mapping strategy."
        )

    # 6) Save merged weights
    out_weights = os.path.join(output_path, "model.safetensors")
    save_file(final_state_dict, out_weights)
    print(f"[Stitch] Saved merged weights: {out_weights}")

    # 7) Merge configs: inject quantization_config into base config if present
    base_config_path = os.path.join(output_path, "config.json")
    lm_config_path = os.path.join(quantized_lm_path, "config.json")

    if os.path.exists(base_config_path) and os.path.exists(lm_config_path):
        with open(base_config_path, "r", encoding="utf-8") as f:
            base_cfg = json.load(f)
        with open(lm_config_path, "r", encoding="utf-8") as f:
            lm_cfg = json.load(f)

        if "quantization_config" in lm_cfg:
            base_cfg["quantization_config"] = lm_cfg["quantization_config"]

        with open(base_config_path, "w", encoding="utf-8") as f:
            json.dump(base_cfg, f, indent=2)

    print(f"✅ [Stitch] Complete. Full VLM saved to: {output_path}")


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

    # 1. Tokenizer
    tok_cfg = deep_get(cfg, "runtime.tokenizer", {}) or {}
    tokenizer = AutoTokenizer.from_pretrained(
        common["model"],
        use_fast=tok_cfg.get("use_fast", True),
        fix_mistral_regex=tok_cfg.get("fix_mistral_regex", True),
        trust_remote_code=trust_remote,
    )

    # 2. Load Model (VLM or LLM)
    print(f"Loading model: {common['model']}...")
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
        print(f"[vlm] Extracted submodule '{lm_attr_name}' for AWQ quantization.")

    lm.eval()
    if hasattr(lm, "config"):
        lm.config.use_cache = False

    # 3. Calibration Data (UltraChat by default)
    ds_name = deep_get(cfg, "dataset.name", "HuggingFaceH4/ultrachat_200k")
    ds_split = deep_get(cfg, "dataset.split", "train_sft")
    seed = int(deep_get(cfg, "dataset.seed", 42))
    n_samples = int(deep_get(cfg, "dataset.samples", 256))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    num_proc = int(deep_get(cfg, "dataset.num_proc", 1))

    dataset = build_ultrachat(
        tokenizer=tokenizer,
        name=ds_name,
        split=ds_split,
        seed=seed,
        n_samples=n_samples,
        max_len=seq_len,
        num_proc=num_proc,
    )

    # Some compressor internals expect name_or_path
    if not getattr(lm, "name_or_path", None):
        setattr(lm, "name_or_path", common["model"])

    recipe = build_awq_recipe(cfg)
    awq_cfg = (
        cfg.get("awq", {}) or {}
    )  # llmcompressor currently requires a *processor* when a dataset is provided.
    # For VLMs, the LM submodule usually doesn't ship processor files, so load the processor from
    # the *base* VLM directory. If that fails (e.g. missing files), fall back to the tokenizer.
    runtime_cfg = cfg.get("runtime", {}) or {}
    proc_path = runtime_cfg.get("processor") or common["model"]
    try:
        processor = AutoProcessor.from_pretrained(
            proc_path, trust_remote_code=trust_remote
        )
    except Exception:
        processor = tokenizer

    awq_cfg = cfg.get("awq", {}) or {}
    oneshot_kwargs = dict(
        model=lm,
        dataset=dataset,
        processor=processor,
        recipe=recipe,
        output_dir=temp_lm_dir,
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        pad_to_max_length=False,  # huge speed + memory win
        batch_size=int(awq_cfg.get("batch_size", 4)),
    )
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)

    print("\nStarting AWQ quantization on LM submodule...")
    oneshot(**oneshot_kwargs)

    # Save LM-specific artifacts to temp (compressed-tensors format)
    lm.save_pretrained(temp_lm_dir, save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(temp_lm_dir)

    # Clean memory (base VLM can be huge)
    del model
    del lm
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Stitch VLM
    stitch_vlm(
        base_model_path=common["model"],
        quantized_lm_path=temp_lm_dir,
        output_path=final_out_dir,
        lm_attr_name=lm_attr_name,
    )

    print(f"Cleaning up {temp_lm_dir}...")
    # shutil.rmtree(temp_lm_dir)

    print(f"\n✅ SUCCESS. VLM (Vision + AWQ-Quantized Text) saved to: {final_out_dir}")


if __name__ == "__main__":
    main()
