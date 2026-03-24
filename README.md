# Quantization Toolkit (AWQ, GPTQ, AutoRound)

YAML-driven scripts for quantizing Hugging Face LLMs and VLMs with `llmcompressor`, then evaluating quality drift with `lm-eval`.

## What This Project Does

- Quantizes causal language models to INT4 (`W4A16`) using:
  - `AWQ`
  - `GPTQ`
  - `AutoRound`
- Supports a vision-language AWQ flow (`scripts/awq_vl.py`) with optional vision-encoder quantization.
- Saves compressed checkpoints in vLLM-friendly format (`save_compressed=True`).
- Runs side-by-side eval between base HF model and quantized vLLM model.

## Repository Layout

```text
.
├── configs/
│   ├── awq.yaml
│   ├── gptq.yaml
│   ├── autoround.yaml
│   ├── eval.yaml
│   └── vlmodel.yaml
├── scripts/
│   ├── awq_yaml.py
│   ├── gptq_yaml.py
│   ├── autoround_yaml.py
│   ├── awq_vl.py
│   ├── eval.py
│   ├── quant_utils.py
│   └── archived/
├── docs/
├── commands.md
├── outputs/         # generated, gitignored
└── eval_results/    # generated, gitignored
```

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support
- Enough VRAM for model + calibration workload

Python packages used by active scripts:

- `torch`
- `transformers`
- `datasets`
- `llmcompressor`
- `auto-round`
- `pyyaml`
- `lm-eval`
- `vllm` (for quantized eval path)

Example install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers datasets llmcompressor auto-round pyyaml lm-eval vllm
```

Note: version compatibility across `torch`/`transformers`/`vllm`/`llmcompressor` can vary by CUDA stack. Pin versions for release reproducibility.

## Quickstart

### 1) Configure

Edit one of:

- `configs/awq.yaml`
- `configs/gptq.yaml`
- `configs/autoround.yaml`
- `configs/vlmodel.yaml` (VLM AWQ)

Minimum required fields for quant scripts:

- `common.model`
- `common.out`

### 2) Run Quantization

AWQ (text model):

```bash
python scripts/awq_yaml.py --config configs/awq.yaml
```

GPTQ:

```bash
python scripts/gptq_yaml.py --config configs/gptq.yaml
```

AutoRound:

```bash
python scripts/autoround_yaml.py --config configs/autoround.yaml
```

AWQ (vision-language model):

```bash
python scripts/awq_vl.py --config configs/vlmodel.yaml
```

Override model/output without editing YAML:

```bash
python scripts/awq_yaml.py --config configs/awq.yaml --model /path/to/model --out outputs/my-awq-model
```

### 3) Run Evaluation

```bash
python scripts/eval.py --config configs/eval.yaml
```

This writes JSON results under `eval_results/...` and prints per-task deltas (`quant - base`).

## Active Scripts

- `scripts/awq_yaml.py`: AWQ quantization for text models.
- `scripts/gptq_yaml.py`: GPTQ quantization.
- `scripts/autoround_yaml.py`: AutoRound quantization.
- `scripts/awq_vl.py`: AWQ quantization with VLM-aware loading/ignores.
- `scripts/eval.py`: runs `lm_eval` for base (HF) and quantized (vLLM).
- `scripts/quant_utils.py`: shared YAML, config, and perf utility helpers.

`scripts/archived/` contains historical experiments and is not the primary release surface.

## Configuration and Tuning

Detailed field reference:

- [`docs/CONFIG_REFERENCE.md`](docs/CONFIG_REFERENCE.md)

Evaluation workflow details:

- [`docs/EVALUATION.md`](docs/EVALUATION.md)

## Outputs

Quantized outputs (`common.out`) typically include:

- `config.json`
- `model-*.safetensors`
- `model.safetensors.index.json`
- tokenizer artifacts
- `recipe.yaml`

These are saved with compressed tensor metadata for efficient serving paths.

## Git Init and First Push

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

## Troubleshooting

- OOM during quantization:
  - Lower `dataset.seq_len`
  - Lower calibration `samples`
  - Lower quantization `batch_size`
  - Enable `awq.cpu_offload`
- Slow calibration/tokenization:
  - Reduce `dataset.num_proc` if RAM constrained
  - Start with smaller sample sizes for quick iteration
- `lm_eval` flag mismatch:
  - Set `apply_chat_template: false` in `configs/eval.yaml` sections if your installed `lm-eval` build lacks that CLI flag.

## Release Documentation

- [`docs/CONFIG_REFERENCE.md`](docs/CONFIG_REFERENCE.md)
- [`docs/EVALUATION.md`](docs/EVALUATION.md)
- [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md)
- [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Disclaimer

This repository automates quantization/evaluation workflows. Accuracy, throughput, and compatibility vary by model family, CUDA stack, and library versions. Validate on your target models and serving runtime before production use.
