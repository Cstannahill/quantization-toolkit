import argparse
import json
import subprocess
from pathlib import Path

import yaml


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(lm_eval_json: dict) -> dict:
    """
    lm-eval output schema can vary slightly by version.
    This function tries to pull out common metrics safely.
    """
    out = {}
    results = lm_eval_json.get("results", {}) or lm_eval_json.get("result", {}) or {}
    for task, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        # Grab a few common keys if present
        keep = {}
        for k in [
            "acc",
            "acc_norm",
            "exact_match",
            "f1",
            "word_perplexity",
            "byte_perplexity",
            "loss",
            "bpb",
            "ppl",
        ]:
            if k in metrics:
                keep[k] = metrics[k]
        out[task] = keep if keep else metrics
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to eval.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    base_model = cfg["models"]["base"]
    quant_model = cfg["models"]["quant"]
    out_dir = Path(cfg.get("output_dir", "eval_results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = ",".join(cfg.get("tasks", ["hellaswag", "lambada_openai"]))
    batch_size = str(cfg.get("batch_size", "auto"))
    limit = cfg.get("limit", None)
    num_fewshot = cfg.get("num_fewshot", 0)

    # Common vLLM args
    vllm_args = cfg.get("vllm", {})
    dtype = vllm_args.get("dtype", "auto")
    gpu_mem = vllm_args.get("gpu_memory_utilization", 0.90)

    def model_args(pretrained: str) -> str:
        # Keep this minimal and deterministic-ish for eval harness
        parts = [
            f"pretrained={pretrained}",
            f"dtype={dtype}",
            f"gpu_memory_utilization={gpu_mem}",
        ]
        # Optional extras you can add in YAML (tensor_parallel_size, max_model_len, etc.)
        for k, v in vllm_args.get("extra", {}).items():
            parts.append(f"{k}={v}")
        return ",".join(parts)

    base_out = out_dir / "base.json"
    quant_out = out_dir / "quant.json"

    # Build commands
    base_cmd = [
        "lm_eval",
        "--model",
        "vllm",
        "--model_args",
        model_args(base_model),
        "--tasks",
        tasks,
        "--batch_size",
        batch_size,
        "--num_fewshot",
        str(num_fewshot),
        "--output_path",
        str(base_out),
    ]
    quant_cmd = [
        "lm_eval",
        "--model",
        "vllm",
        "--model_args",
        model_args(quant_model),
        "--tasks",
        tasks,
        "--batch_size",
        batch_size,
        "--num_fewshot",
        str(num_fewshot),
        "--output_path",
        str(quant_out),
    ]

    if limit is not None:
        base_cmd += ["--limit", str(limit)]
        quant_cmd += ["--limit", str(limit)]

    run(base_cmd)
    run(quant_cmd)

    base = extract_metrics(load_json(base_out))
    quant = extract_metrics(load_json(quant_out))

    # Simple diff print
    print("\n=== DELTAS (quant - base) ===")
    for task in sorted(set(base) | set(quant)):
        b = base.get(task, {})
        q = quant.get(task, {})
        keys = sorted(set(b) | set(q))
        if not keys:
            continue
        print(f"\n[{task}]")
        for k in keys:
            bv = b.get(k)
            qv = q.get(k)
            if isinstance(bv, (int, float)) and isinstance(qv, (int, float)):
                print(f"  {k:18s} base={bv:.6f}  quant={qv:.6f}  delta={qv-bv:+.6f}")
            else:
                # Non-numeric or missing
                print(f"  {k:18s} base={bv}  quant={qv}")

    print(f"\nWrote:\n  {base_out}\n  {quant_out}\n")


if __name__ == "__main__":
    main()
