# Development Utilities

This directory contains debugging and utility scripts used during development. These are not part of the main quantization/evaluation workflow.

## Scripts

- `checkmap.py` - Quick inspection of model attention layer shapes
- `fixconfig.py` - Patches config.json to remove incompatible fields (scale_dtype, zp_dtype)
- `test.bash` - Collection of direct lm_eval command examples for manual testing

## Usage

These scripts are for developer convenience only. They may not be maintained or updated with the same rigor as the main scripts in `scripts/`.

For the primary quantization and evaluation workflows, use:

- `scripts/awq_yaml.py`
- `scripts/gptq_yaml.py`
- `scripts/autoround_yaml.py`
- `scripts/eval.py`
