import argparse
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

def build_ultrachat_text_dataset(tokenizer, n_samples: int):
    # UltraChat is a nice default calibration set for instruct/chat models.
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")

    # Build prompt text using the model's chat template (recommended for chat models)
    ds = ds.shuffle(seed=42).select(range(n_samples))
    ds = ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["messages"], tokenize=False)})
    ds = ds.remove_columns([c for c in ds.column_names if c != "text"])

    # Tokenize. Docs example uses add_special_tokens=False (because chat template already adds them)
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
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--calib", type=int, default=512, help="Calibration samples (default: 512)")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype="auto")

    dataset = build_ultrachat_text_dataset(tokenizer, args.calib)

    recipe = [
        # W4A16 = 4-bit weights, 16-bit activations (common “int4 weight-only” serving setup)
        GPTQModifier(scheme="W4A16", targets=["Linear"], ignore=["lm_head"]),
    ]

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
