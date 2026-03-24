# Contributing

## Scope

This repository focuses on model quantization and evaluation workflows:

- AWQ (`scripts/awq_yaml.py`)
- GPTQ (`scripts/gptq_yaml.py`)
- AutoRound (`scripts/autoround_yaml.py`)
- VLM AWQ (`scripts/awq_vl.py`)
- Eval comparison (`scripts/eval.py`)

## Development Guidelines

- Keep entry points YAML-driven.
- Prefer adding knobs in YAML before adding new hardcoded script constants.
- Keep defaults safe for mid-range GPUs (OOM-resistant first).
- Treat `scripts/archived/` as historical; avoid depending on it in new docs.

## Making Changes

1. Update relevant script(s).
2. Update matching YAML examples.
3. Update docs (`README.md` and `docs/*.md`) when behavior changes.
4. Run at least one targeted smoke test.

## Testing Expectations

For quantization changes:

- Verify script starts and processes calibration data.
- Verify artifacts are written to `common.out`.
- Validate resulting model load in expected runtime.

For eval changes:

- Verify both base and quantized `lm_eval` invocations complete.
- Verify delta printout and output JSON file generation.

## Documentation Standards

- Commands must use active scripts.
- Keep examples minimal and reproducible.
- Annotate risky settings (VRAM-heavy, slow, or compatibility-sensitive).

## Pull Requests

A good PR includes:

- Clear statement of what changed and why.
- Updated docs/config examples.
- Validation evidence (commands run, logs, or output paths).
