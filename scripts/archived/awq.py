import argparse
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier

def build_ultrachat_text_dataset(tokenizer, n_samples: int):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    ds = ds.shuffle(seed=42).select(range(n_samples))
    ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})
    ds = ds.remove_columns([c for c in ds.column_names if c != "text"])
    ds = ds.map(
        lambda x: tokenizer(
            x["text"],
            padding=False,
            truncation=True,
            max_length=2048,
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
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", dtype="auto")

    dataset = build_ultrachat_text_dataset(tokenizer, args.calib)

    # Official AWQ recipe shape
    recipe = [
        AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"]),
    ]  # :contentReference[oaicite:13]{index=13}

    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        output_dir=args.out,
        max_seq_length=2048,
        num_calibration_samples=args.calib,
    )

if __name__ == "__main__":
    main()
