# Evaluation Guide

This project evaluates base and quantized models by running `lm_eval` twice:

- Base model via HF backend (`--model hf`)
- Quantized model via vLLM backend (`--model vllm`)

Then it prints per-task metric deltas (`quant - base`).

## Prerequisites

- `lm_eval` installed and callable from shell
- `vllm` installed for quantized path
- Quantized checkpoint already generated in `outputs/...`

## 1) Configure `configs/eval.yaml`

Set at minimum:

- `models.base`: base model path/id
- `models.quant`: quantized model path

Typical starter config:

```yaml
models:
  base: "/path/to/base-model"
  quant: "outputs/model-awq-w4a16"

output_dir: "eval_results/my-run"

tasks:
  - hellaswag
  - lambada_openai

limit: 200
num_fewshot: 0

batch_size:
  base: 1
  quant: auto
```

## 2) Run

```bash
python scripts/eval.py --config configs/eval.yaml
```

Artifacts written:

- `<output_dir>/base_hf.json`
- `<output_dir>/quant_vllm.json`

## 3) Interpret Deltas

The script prints task blocks and metrics like:

- `acc`
- `acc_norm`
- `perplexity` / `ppl`
- `loss`
- `bpb`

Interpretation:

- Positive delta on accuracy metrics is better for quantized model.
- Negative delta on perplexity/loss metrics is better for quantized model.
- Small regressions are expected; compare against memory/throughput gains.

## Operational Tips

- Start with `limit: 100-200` for quick comparisons, then rerun full.
- Keep the same task list and few-shot settings across experiments.
- Avoid changing both quantization method and eval config in one run.
- Store eval JSON outputs per experiment for reproducibility.

## Common Failures

- `lm_eval` unknown flag for chat template:
  - Disable `apply_chat_template` in `hf`/`vllm` sections.
- vLLM OOM:
  - Lower `vllm.gpu_memory_utilization`
  - Lower `vllm.extra.max_model_len`
- Path loading errors:
  - Verify `models.quant` points to directory containing model and tokenizer files.

