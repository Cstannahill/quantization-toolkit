import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_round.calib_dataset import get_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier
import torch._dynamo
torch._dynamo.disable()
torch.use_deterministic_algorithms(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

def build_modifier(args) -> AutoRoundModifier:
    # Core AutoRound settings (these exist in the public API)
    # Docs show AutoRoundModifier supports iters, enable_torch_compile, batch_size, device_ids, etc. :contentReference[oaicite:1]{index=1}
    candidate_kwargs = {
        "iters": args.iters,
        "batch_size": args.batch_size,
        "enable_torch_compile": (not args.no_compile),
        "ignore": ["lm_head"],
        # Force INT4 weight-only W4A16 w/ group size (matches docs sample yaml structure) :contentReference[oaicite:2]{index=2}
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
                    "group_size": args.group_size,
                },
            }
        },
    }

    # Optional multi-GPU dispatch string (only pass if this llmcompressor version supports it)
    if args.device_ids is not None:
        candidate_kwargs["device_ids"] = args.device_ids  # "auto" or "0,1" per docs :contentReference[oaicite:3]{index=3}

    # Filter kwargs to the fields supported by *your installed* AutoRoundModifier
    supported = set(getattr(AutoRoundModifier, "model_fields", {}).keys())
    safe_kwargs = {k: v for k, v in candidate_kwargs.items() if k in supported}

    return AutoRoundModifier(**safe_kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device-ids", default=None, help='Optional: "auto" or "0,1" (only if supported)')
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        fix_mistral_regex=True,
        trust_remote_code=True,
)

    # Load on GPU automatically; for larger models you can switch to device_map=None + sequential onloading
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype="auto",          # avoids the torch_dtype deprecation warning
        low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False  # reduces memory during calibration/tuning

    # AutoRound's helper builds a calib set (defaults to pile-10k in their examples)
    ds = get_dataset(tokenizer=tok, seqlen=args.seq_len, nsamples=args.calib)

    recipe = build_modifier(args)

    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=args.seq_len,
        num_calibration_samples=args.calib,
        shuffle_calibration_samples=args.shuffle,
        output_dir=args.out,
    )

    # Save in compressed-tensors format for vLLM-friendly load paths
    model.save_pretrained(args.out, save_compressed=True, safe_serialization=True)
    tok.save_pretrained(args.out)

    print(f"\n✅ Saved AutoRound INT4 (W4A16, group={args.group_size}) to: {args.out}")


if __name__ == "__main__":
    main()
