import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(lm_eval_json: dict) -> dict:
    out: Dict[str, Any] = {}
    results = lm_eval_json.get("results", {}) or lm_eval_json.get("result", {}) or {}
    for task, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        keep = {}
        for k in ["acc", "acc_norm", "perplexity", "ppl", "loss", "bpb"]:
            if k in metrics:
                keep[k] = metrics[k]
        out[task] = keep if keep else metrics
    return out


def _kv_args(pretrained: str, args: Dict[str, Any]) -> str:
    parts = [f"pretrained={pretrained}"]
    extra = (args.get("extra") or {}) if isinstance(args, dict) else {}
    for k, v in (args or {}).items():
        if k in ("extra", "apply_chat_template", "fewshot_as_multiturn"):
            # These are lm-eval CLI flags in many versions; passing them through
            # model_args can leak into transformers/vllm and crash.
            continue
        if isinstance(v, bool):
            parts.append(f"{k}={'True' if v else 'False'}")
        else:
            parts.append(f"{k}={v}")
    for k, v in extra.items():
        if isinstance(v, bool):
            parts.append(f"{k}={'True' if v else 'False'}")
        else:
            parts.append(f"{k}={v}")
    return ",".join(parts)


def _get_batch_size(cfg: Dict[str, Any], which: str, default: str) -> str:
    bs = cfg.get("batch_size", default)
    if isinstance(bs, dict):
        return str(bs.get(which, default))
    return str(bs)


def _model_paths(cfg: Dict[str, Any]) -> Tuple[str, str]:
    models = cfg.get("models", {})
    if not isinstance(models, dict) or "base" not in models or "quant" not in models:
        raise ValueError("eval yaml must include models.base and models.quant")
    return str(models["base"]), str(models["quant"])


def _maybe_add_chat_flags(cmd: list[str], section: Dict[str, Any]) -> list[str]:
    # lm-eval added these as top-level flags (not model_args).
    # If your lm-eval build doesn't support them, it will error immediately.
    # In that case: set apply_chat_template: false in the yaml.
    if section.get("apply_chat_template", False):
        cmd.append("--apply_chat_template")
        if section.get("fewshot_as_multiturn", False):
            cmd.append("--fewshot_as_multiturn")
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args_ns = ap.parse_args()

    cfg = yaml.safe_load(Path(args_ns.config).read_text(encoding="utf-8")) or {}

    base_model, quant_model = _model_paths(cfg)
    out_dir = Path(cfg.get("output_dir", "eval_results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = ",".join(cfg.get("tasks", ["hellaswag", "lambada_openai"]))
    limit = cfg.get("limit", None)
    num_fewshot = cfg.get("num_fewshot", 0)

    hf_args: Dict[str, Any] = cfg.get("hf", {}) or {}
    vllm_args: Dict[str, Any] = cfg.get("vllm", {}) or {}

    # HF defaults tuned for your setup
    hf_args.setdefault("device_map", "auto")
    hf_args.setdefault("dtype", "auto")
    hf_args.setdefault("low_cpu_mem_usage", True)
    hf_args.setdefault("trust_remote_code", True)

    # vLLM defaults tuned to avoid 131072 KV reservation and torch.compile stalls
    vllm_args.setdefault("dtype", "auto")
    vllm_args.setdefault("gpu_memory_utilization", 0.88)
    vllm_args.setdefault("extra", {})
    vllm_args["extra"].setdefault("max_model_len", 4096)
    vllm_args["extra"].setdefault("enforce_eager", True)

    base_out = out_dir / "base_hf.json"
    quant_out = out_dir / "quant_vllm.json"

    base_cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        _kv_args(base_model, hf_args),
        "--tasks",
        tasks,
        "--batch_size",
        _get_batch_size(cfg, "base", default="1"),
        "--num_fewshot",
        str(num_fewshot),
        "--output_path",
        str(base_out),
    ]
    base_cmd = _maybe_add_chat_flags(base_cmd, hf_args)

    quant_cmd = [
        "lm_eval",
        "--model",
        "vllm",
        "--model_args",
        _kv_args(quant_model, vllm_args),
        "--tasks",
        tasks,
        "--batch_size",
        _get_batch_size(cfg, "quant", default="auto"),
        "--num_fewshot",
        str(num_fewshot),
        "--output_path",
        str(quant_out),
    ]
    quant_cmd = _maybe_add_chat_flags(quant_cmd, vllm_args)

    if limit is not None:
        base_cmd += ["--limit", str(limit)]
        quant_cmd += ["--limit", str(limit)]

    run(base_cmd)
    run(quant_cmd)

    base = extract_metrics(load_json(base_out))
    quant = extract_metrics(load_json(quant_out))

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
                print(f"  {k:12s} base={bv:.6f}  quant={qv:.6f}  delta={qv-bv:+.6f}")
            else:
                print(f"  {k:12s} base={bv}  quant={qv}")

    print(f"\nWrote:\n  {base_out}\n  {quant_out}\n")


if __name__ == "__main__":
    main()
