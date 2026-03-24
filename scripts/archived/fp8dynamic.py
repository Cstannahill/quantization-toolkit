# scripts/fp8_dynamic.py
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local path")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)

    # W8A8-FP8 (dynamic activations)
    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=["lm_head"],
    )

    oneshot(model=model, recipe=recipe)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved FP8_DYNAMIC model to: {args.out}")

if __name__ == "__main__":
    main()
