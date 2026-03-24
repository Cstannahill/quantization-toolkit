# awq_safe.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.args import DatasetArguments
from llmcompressor.modifiers.awq import AWQModifier

def main():
    model_id = "/mnt/s/Code/Models/UC/Gemma-3-270m-heretic"
    out_dir  = "outputs/Gemma-3-270m-heretic-awq-w4a16"

    # Optional: reduce fragmentation OOMs
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

    # Load model *on CPU*; sequential onloading will move pieces to GPU as needed
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map=None,          # keep it on CPU initially
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)

    # Dataset/calibration knobs
    ds_args = DatasetArguments(
        dataset="open_platypus",  # swap to your preferred calibration source
        split="train",
        num_calibration_samples=128,
        max_seq_length=128,
        batch_size=1,             # critical for VRAM
        pad_to_max_length=False,  # padding can inflate compute/mem
        sequential_offload_device="cpu",  # keep sequential pipeline offloading to CPU
    )

    # AWQ recipe hardened for low VRAM
    recipe = [
        AWQModifier(
            offload_device=torch.device("cpu"),  # key: trades time for lower VRAM
        )
    ]

    # IMPORTANT: do NOT set pipeline="basic" (that disables sequential onloading)
    oneshot(
        model=model,
        tokenizer=tok,
        dataset_arguments=ds_args,
        recipe=recipe,
        output_dir=out_dir,
    )

if __name__ == "__main__":
    main()
