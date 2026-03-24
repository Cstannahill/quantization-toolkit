## AWQ (Text Models)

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

## AWQ (Vision-Language Models)

```bash
python scripts/awq_vl.py --config configs/vlmodel.yaml
```

## GPTQ

```bash
python scripts/gptq_yaml.py --config configs/gptq.yaml
```

## AutoRound

```bash
python scripts/autoround_yaml.py --config configs/autoround.yaml
```

## Evaluation (Base HF vs Quantized vLLM)

```bash
python scripts/eval.py --config configs/eval.yaml
```

## Direct lm_eval Examples

```bash
lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-gptq-w4a16,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/gptq_vllm.json

lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-autoround-w4a16-g128,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/autoround_vllm.json

lm_eval --model vllm --model_args "pretrained=outputs/llama3.3-8b-awq-w4a16,dtype=auto,gpu_memory_utilization=0.88,enforce_eager=True,max_model_len=4096" --tasks hellaswag,lambada_openai --batch_size auto --limit 200 --output_path eval_results/llama3.3-8b-opus/awq_vllm.json
```

## Notes

- `scripts/archived/` contains historical scripts; prefer the YAML-based entry points above for current workflows.
- For repeatable runs, keep YAML files in version control and override only when needed.

