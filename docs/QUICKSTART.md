# Quickstart Guide

This guide provides the most common commands for quantizing and evaluating models.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers datasets llmcompressor auto-round pyyaml lm-eval vllm
```

## Quantization

### AWQ (Text Models)

```bash
python scripts/awq_yaml.py --config configs/awq.yaml
```

Override model/output without editing YAML:

```bash
python scripts/awq_yaml.py \
  --config configs/awq.yaml \
  --model "/path/to/model" \
  --out "outputs/model-awq-w4a16"
```

### GPTQ

```bash
python scripts/gptq_yaml.py --config configs/gptq.yaml
```

### AutoRound

```bash
python scripts/autoround_yaml.py --config configs/autoround.yaml
```

## Evaluation

Run evaluation comparing base HF model vs quantized vLLM model:

```bash
python scripts/eval.py --config configs/eval.yaml
```

This writes JSON results under `eval_results/...` and prints per-task deltas.

### Direct lm_eval Examples

For manual testing or custom configurations:

```bash
lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-gptq-w4a16,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/gptq_vllm.json

lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-autoround-w4a16-g128,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/autoround_vllm.json

lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-awq-w4a16,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/awq_vllm.json
```

## Notes

- For repeatable runs, keep YAML files in version control and override only when needed.
- See `docs/CONFIG_REFERENCE.md` for detailed configuration options.
- See `docs/EVALUATION.md` for evaluation workflow details.
- See `docs/RELEASE_CHECKLIST.md` for release preparation.
- See `CONTRIBUTING.md` for development guidelines.
