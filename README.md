# Quantization Toolkit (AWQ, GPTQ, AutoRound)

YAML-driven scripts for quantizing Hugging Face LLMs with `llmcompressor`, then evaluating quality drift with `lm-eval`.

## Installation

```bash
# Clone the repository
git clone https://github.com/Cstannahill/quantization-toolkit.git
cd quantization-toolkit

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch transformers datasets llmcompressor auto-round pyyaml lm-eval vllm
```

**Note:** Version compatibility across `torch`/`transformers`/`vllm`/`llmcompressor` can vary by CUDA stack. Pin versions for release reproducibility.

## What This Project Does

- Quantizes causal language models to INT4 (`W4A16`) using:
  - **AWQ** (Activation-aware Weight Quantization)
  - **GPTQ** (Post-Training Quantization)
  - **AutoRound** (Advanced rounding-based quantization)
- Saves compressed checkpoints in vLLM-friendly format (`save_compressed=True`).
- Runs side-by-side evaluation comparing base HF model vs quantized vLLM model.

## Quick Start

For a fast introduction with copy-paste commands, see **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## Repository Layout

```text
.
├── configs/           # YAML configuration files
│   ├── awq.yaml
│   ├── gptq.yaml
│   ├── autoround.yaml
│   └── eval.yaml
├── scripts/           # Main entry points
│   ├── awq_yaml.py
│   ├── gptq_yaml.py
│   ├── autoround_yaml.py
│   ├── eval.py
│   └── quant_utils.py
├── docs/              # Detailed documentation
│   ├── CONFIG_REFERENCE.md
│   ├── EVALUATION.md
│   ├── RELEASE_CHECKLIST.md
│   ├── CONTRIBUTING.md
│   └── QUICKSTART.md
├── outputs/           # Generated quantized models (gitignored)
├── eval_results/      # Evaluation outputs (gitignored)
└── README.md          # This file
```

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support
- Sufficient VRAM for model + calibration workload

## Usage

### 1. Configure

Edit one of the YAML configs in `configs/`:

- `awq.yaml` - AWQ quantization
- `gptq.yaml` - GPTQ quantization
- `autoround.yaml` - AutoRound quantization
- `eval.yaml` - Evaluation settings

Minimum required fields:

- `common.model` - model ID or local path
- `common.out` - output directory for quantized artifacts

### 2. Run Quantization

```bash
python scripts/awq_yaml.py --config configs/awq.yaml
python scripts/gptq_yaml.py --config configs/gptq.yaml
python scripts/autoround_yaml.py --config configs/autoround.yaml
```

Override model/output without editing YAML:

```bash
python scripts/awq_yaml.py \
  --config configs/awq.yaml \
  --model "/path/to/model" \
  --out "outputs/my-awq-model"
```

### 3. Evaluate

```bash
python scripts/eval.py --config configs/eval.yaml
```

This runs `lm_eval` for both base (HF) and quantized (vLLM) models, writes JSON results under `eval_results/`, and prints per-task deltas.

## Documentation

| Topic                   | File                                                     |
| ----------------------- | -------------------------------------------------------- |
| Configuration reference | [`docs/CONFIG_REFERENCE.md`](docs/CONFIG_REFERENCE.md)   |
| Evaluation guide        | [`docs/EVALUATION.md`](docs/EVALUATION.md)               |
| Release checklist       | [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md) |
| Contributing            | [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md)           |
| Quick commands          | [`docs/QUICKSTART.md`](docs/QUICKSTART.md)               |

## Active Scripts

- `scripts/awq_yaml.py` - AWQ quantization for text models
- `scripts/gptq_yaml.py` - GPTQ quantization
- `scripts/autoround_yaml.py` - AutoRound quantization
- `scripts/eval.py` - Evaluation comparing base HF vs quantized vLLM
- `scripts/quant_utils.py` - Shared utilities (YAML loading, config resolution, performance helpers)

**Note:** `scripts/archived/` (if present) contains historical experiments and is not the primary release surface.

## Outputs

Quantized checkpoints (`common.out`) typically include:

- `config.json`
- `model-*.safetensors`
- `model.safetensors.index.json`
- Tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`)
- `chat_template.jinja` (if applicable)
- `recipe.yaml` (quantization recipe)

These are saved with compressed tensor metadata for efficient serving.

## Troubleshooting

**OOM during quantization:**

- Lower `dataset.seq_len`
- Reduce calibration `samples`
- Lower quantization `batch_size`
- Enable `awq.cpu_offload`

**Slow calibration/tokenization:**

- Reduce `dataset.num_proc` if RAM constrained
- Start with smaller sample sizes for quick iteration

**lm_eval flag mismatch:**

- Set `apply_chat_template: false` in `configs/eval.yaml` sections if your installed `lm-eval` lacks that CLI flag.

**vLLM OOM during eval:**

- Lower `vllm.gpu_memory_utilization`
- Reduce `vllm.extra.max_model_len`

## Disclaimer

This repository automates quantization/evaluation workflows. Accuracy, throughput, and compatibility vary by model family, CUDA stack, and library versions. Validate on your target models and serving runtime before production use.
