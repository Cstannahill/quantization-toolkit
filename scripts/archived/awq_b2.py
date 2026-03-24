import argparse
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier, AWQMapping

def build_ultrachat(tokenizer, n_samples: int, max_len: int):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    ds = ds.shuffle(seed=42).select(range(n_samples))

    ds = ds.map(lambda x: {
        "text": tokenizer.apply_chat_template(x["messages"], tokenize=False)
    })

    ds = ds.remove_columns([c for c in ds.column_names if c != "text"])

    # IMPORTANT: don't pre-pad to max_len
    ds = ds.map(
        lambda x: tokenizer(
            x["text"],
            padding=False,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        ),
        remove_columns=["text"],
    )
    return ds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--n-grid", type=int, default=10)
    ap.add_argument("--cpu-offload", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        fix_mistral_regex=True,
        trust_remote_code=True,
)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype="auto",
    )
    model.eval()
    # Avoid KV-cache overhead during calibration/smoothing
    if hasattr(model, "config"):
        model.config.use_cache = False

    dataset = build_ultrachat(tokenizer, args.calib, args.seq_len)
    mappings = [
        AWQMapping("re:.*input_layernorm", ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"]),
        # omit: AWQMapping("re:.*v_proj", ["re:.*o_proj"])  # causes “incompatible” on some GQA models
        AWQMapping("re:.*post_attention_layernorm", ["re:.*gate_proj", "re:.*up_proj"]),
        AWQMapping("re:.*up_proj", ["re:.*down_proj"]),
    ]
    recipe = [
        AWQModifier(
            mappings=mappings,
            ignore=["lm_head"],
            scheme="W4A16_ASYM",
            targets=["Linear"],
            n_grid=args.n_grid,
            offload_device=("cpu" if args.cpu_offload else None),
        ),
    ]

    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        output_dir=args.out,
        max_seq_length=args.seq_len,
        num_calibration_samples=args.calib,
        pad_to_max_length=False,   # huge for speed
        batch_size=args.batch_size # batched calibration support
    )

if __name__ == "__main__":
    main()
