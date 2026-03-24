# Release Checklist

Use this checklist before tagging or publishing.

## Code and Config

- [ ] Active scripts run with current YAML examples:
  - `scripts/awq_yaml.py`
  - `scripts/gptq_yaml.py`
  - `scripts/autoround_yaml.py`
  - `scripts/awq_vl.py` (if VLM support is claimed)
  - `scripts/eval.py`
- [ ] Config YAML files under `configs/` (`awq.yaml`, `gptq.yaml`, `autoround.yaml`, `eval.yaml`, `vlmodel.yaml`) are valid and up to date.
- [ ] Archived scripts are clearly marked non-primary (`scripts/archived/`).

## Documentation

- [ ] `README.md` reflects current script names and usage.
- [ ] `commands.md` examples point to active scripts.
- [ ] `docs/CONFIG_REFERENCE.md` matches script behavior.
- [ ] `docs/EVALUATION.md` tested with at least one run.
- [ ] `CONTRIBUTING.md` includes expected workflow.

## Reproducibility

- [ ] Pin dependency versions used for release (in your environment tooling).
- [ ] Record CUDA + GPU + driver version used to validate.
- [ ] Keep at least one validated quantized output artifact path for smoke checks.
- [ ] Keep one evaluation result JSON per quant method for baseline comparison.

## Safety and Packaging

- [ ] Do not package secrets, private model paths, or local-only credentials.
- [ ] Decide whether large `outputs/` and `eval_results/` artifacts are excluded from release bundles.
- [ ] Validate licensing/redistribution constraints for any referenced models.

## Final Verification

- [ ] Run one end-to-end smoke test: quantize then evaluate.
- [ ] Verify generated model loads in intended serving runtime (e.g., vLLM).
- [ ] Confirm all docs commands are copy-pasteable in a clean shell.

