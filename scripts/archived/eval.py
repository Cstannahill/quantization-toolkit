import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class EvalResult:
    name: str
    loss: float
    ppl: float
    tokens: int


def _load_tokenizer(model_path: str, fix_mistral_regex: bool):
    # Some tokenizers trigger the "mistral regex" warning; Transformers supports a fix flag in newer versions.
    # If your version doesn't support it, we silently fall back.
    kwargs = {"use_fast": True}
    if fix_mistral_regex:
        kwargs["fix_mistral_regex"] = True

    try:
        return AutoTokenizer.from_pretrained(model_path, **kwargs)
    except TypeError:
        # transformers too old for fix_mistral_regex
        kwargs.pop("fix_mistral_regex", None)
        return AutoTokenizer.from_pretrained(model_path, **kwargs)


def _make_blocks(tokenizer, texts: List[str], seq_len: int, max_blocks: int) -> List[torch.Tensor]:
    joined = "\n\n".join([t for t in texts if t and not t.isspace()])
    enc = tokenizer(joined, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]  # (T,)
    # Need at least seq_len+1 for next-token loss
    if ids.numel() < seq_len + 1:
        raise RuntimeError(f"Not enough tokens for seq_len={seq_len}. Got {ids.numel()} tokens.")

    # Non-overlapping fixed blocks (fast + stable)
    n_blocks = min(max_blocks, (ids.numel() - 1) // seq_len)
    blocks = []
    for i in range(n_blocks):
        start = i * seq_len
        end = start + seq_len + 1  # +1 so we can shift labels
        chunk = ids[start:end]
        if chunk.numel() == seq_len + 1:
            blocks.append(chunk)
    return blocks


@torch.inference_mode()
def eval_nll(model_path: str, name: str, dataset_id: str, split: str, text_col: str,
             seq_len: int, max_blocks: int, batch_size: int, fix_mistral_regex: bool) -> EvalResult:
    tok = _load_tokenizer(model_path, fix_mistral_regex=fix_mistral_regex)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        dtype="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    ds = load_dataset(dataset_id, split=split)
    texts = ds[text_col]

    blocks = _make_blocks(tok, texts, seq_len=seq_len, max_blocks=max_blocks)

    device = next((p.device for p in model.parameters() if p is not None), torch.device("cpu"))

    total_nll = 0.0
    total_tokens = 0

    # Each block is seq_len+1; we compute loss on the last seq_len tokens (shifted)
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i:i + batch_size]
        x = torch.stack(batch, dim=0).to(device)  # (B, L+1)

        input_ids = x[:, :-1]   # (B, L)
        labels = x[:, 1:]       # (B, L)

        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            out = model(input_ids=input_ids)
            logits = out.logits  # (B, L, V)

            # CE over all tokens, summed (so we can aggregate exactly)
            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="sum",
            )

        total_nll += float(nll.item())
        total_tokens += labels.numel()

    mean_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(mean_loss) if mean_loss < 50 else float("inf")
    return EvalResult(name=name, loss=mean_loss, ppl=ppl, tokens=total_tokens)


def print_table(results: List[EvalResult], baseline_name: str | None):
    base = next((r for r in results if r.name == baseline_name), None) if baseline_name else None

    headers = ["model", "mean_loss", "ppl", "tokens", "Δloss", "Δppl"]
    rows: List[List[str]] = []

    for r in results:
        dloss = (r.loss - base.loss) if base else None
        dppl = (r.ppl - base.ppl) if base else None
        rows.append([
            r.name,
            f"{r.loss:.6f}",
            f"{r.ppl:.3f}",
            str(r.tokens),
            f"{dloss:+.6f}" if dloss is not None else "-",
            f"{dppl:+.3f}" if dppl is not None else "-",
        ])

    # Simple markdown table
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wikitext", help="HF dataset id")
    ap.add_argument("--config", default="wikitext-2-raw-v1", help="HF dataset config/name")
    ap.add_argument("--split", default="test")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-blocks", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--fix-mistral-regex", action="store_true")

    ap.add_argument("--baseline-name", default=None, help="Name to use as baseline for deltas")
    ap.add_argument("--model", action="append", required=True,
                    help='Repeatable: --model "name=/path/or/hf_id"')
    args = ap.parse_args()

    dataset_id = args.dataset
    if args.config:
        dataset_id = f"{args.dataset}"

    results: List[EvalResult] = []
    for spec in args.model:
        if "=" not in spec:
            raise SystemExit('Each --model must be "name=path_or_id"')
        name, path = spec.split("=", 1)
        # datasets config is passed via name=... when loading
        # load_dataset needs dataset id + config separately
        # so we do load_dataset(args.dataset, args.config, split=...)
        # by temporarily overriding inside eval_nll call
        res = eval_nll(
            model_path=path,
            name=name,
            dataset_id=(args.dataset, args.config),
            split=args.split,
            text_col=args.text_col,
            seq_len=args.seq_len,
            max_blocks=args.max_blocks,
            batch_size=args.batch_size,
            fix_mistral_regex=args.fix_mistral_regex,
        )
        results.append(res)

    print_table(results, baseline_name=args.baseline_name)


# Small wrapper to allow (dataset, config) tuple in eval_nll
def load_dataset(dataset_id, split):
    if isinstance(dataset_id, tuple):
        ds, cfg = dataset_id
        return __import__("datasets").load_dataset(ds, cfg, split=split)
    return __import__("datasets").load_dataset(dataset_id, split=split)


if __name__ == "__main__":
    main()
