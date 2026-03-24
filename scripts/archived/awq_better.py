import argparse
import os
import random

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier


def format_example_to_text(tokenizer, ex, add_generation_prompt: bool):
    """
    Tries to use the model's chat template when available.
    Falls back to a simple role/content format.
    """
    msgs = ex.get("messages", None)
    if msgs is None:
        # already plain text datasets (or custom jsonl with {"text": ...})
        return ex.get("text", "")

    # HuggingFace chat template path (best)
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    # Fallback (less ideal, but works)
    parts = []
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"{role}:\n{content}\n")
    if add_generation_prompt:
        parts.append("assistant:\n")
    return "\n".join(parts)


def build_calib_dataset(
    tokenizer,
    source: str,
    n_samples: int,
    max_length: int,
    min_length: int,
    seed: int,
    add_generation_prompt: bool,
    oversample_factor: int = 4,
):
    """
    - Oversamples then filters by token length
    - Biases toward longer sequences (helps calibrate outliers)
    """
    if os.path.isfile(source):
        # custom json/jsonl/csv via HF datasets loader
        ds = load_dataset("json", data_files=source, split="train")
    else:
        # default: ultrachat sft split
        ds = load_dataset(source, split="train_sft")

    ds = ds.shuffle(seed=seed)

    # oversample first so filtering doesn't starve us
    take = min(len(ds), n_samples * oversample_factor)
    ds = ds.select(range(take))

    def to_text(ex):
        return {"text": format_example_to_text(tokenizer, ex, add_generation_prompt)}

    ds = ds.map(to_text)

    def tok(ex):
        out = tokenizer(
            ex["text"],
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
            padding=False,
        )
        out["length"] = len(out["input_ids"])
        return out

    ds = ds.map(tok, remove_columns=[c for c in ds.column_names if c != "text"])

    # filter out tiny samples
    ds = ds.filter(lambda x: x["length"] >= min_length)

    # prefer longer samples (better outlier coverage)
    ds = ds.sort("length", reverse=True)

    # final select
    if len(ds) < n_samples:
        raise RuntimeError(
            f"Not enough calibration samples after filtering: have {len(ds)}, need {n_samples}. "
            f"Lower --min-len or increase oversample_factor / choose a larger dataset."
        )
    ds = ds.select(range(n_samples))

    # return tokenized dataset only
    ds = ds.remove_columns(["text"])
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local folder path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--min-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)

    # Calibration source:
    # - HF dataset name (default: HuggingFaceH4/ultrachat_200k)
    # - OR path to a local jsonl with {"text": "..."} rows
    ap.add_argument("--calib-source", default="HuggingFaceH4/ultrachat_200k")

    # If your calib data is "prompt-only", set this true so the template ends with assistant prefix
    ap.add_argument("--add-generation-prompt", action="store_true")

    # Quant scheme
    ap.add_argument("--scheme", default="W4A16_ASYM")

    # Memory behavior
    ap.add_argument("--cpu-offload", action="store_true", help="Offload AWQ cached tensors to CPU (slower, safer)")
    ap.add_argument("--load-on-cpu", action="store_true", help="Load model on CPU first (VRAM-safe, needs RAM)")

    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Model loading: VRAM-safe option
    if args.load_on_cpu:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=None,            # keep on CPU initially
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map="auto",
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

    model.eval()

    dataset = build_calib_dataset(
        tokenizer=tokenizer,
        source=args.calib_source,
        n_samples=args.calib,
        max_length=args.seq_len,
        min_length=args.min_len,
        seed=args.seed,
        add_generation_prompt=args.add_generation_prompt,
    )

    recipe = [
        AWQModifier(
            ignore=["lm_head"],
            scheme=args.scheme,
            targets=["Linear"],
            duo_scaling=True,
            offload_device=torch.device("cpu") if args.cpu_offload else None,
        ),
    ]

    with torch.inference_mode():
        oneshot(
            model=model,
            dataset=dataset,
            recipe=recipe,
            output_dir=args.out,
            max_seq_length=args.seq_len,
            num_calibration_samples=args.calib,
            # default oneshot pipeline uses sequential onloading; keep it for big models
            # (you can force pipeline="basic" to disable sequential onloading)
        )


if __name__ == "__main__":
    main()
