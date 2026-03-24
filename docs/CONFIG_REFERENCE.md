# Configuration Reference

All primary config files live under `configs/` at repository root.

This project is YAML-driven. Every quantization script requires:

- `common.model`: model id or local model path
- `common.out`: output directory for quantized artifacts

## Shared Runtime Fields (`runtime`)

Used by quantization scripts:

- `device_map` (`auto` recommended)
- `dtype` (`auto`, `float16`, `bfloat16` depending on model/hardware)
- `trust_remote_code` (`true` for custom model classes)
- `tokenizer.use_fast`
- `tokenizer.fix_mistral_regex`
- `perf.tf32` (enables TF32 matmul where available)
- `perf.sdpa` (`flash`, `mem_efficient`, `math`, `auto`)

`perf` is applied by `scripts/quant_utils.py::apply_perf_defaults`.

## `awq.yaml`

Top-level keys:

- `common`
- `runtime`
- `dataset`
- `awq`

`dataset`:

- `name` (default: `HuggingFaceH4/ultrachat_200k`)
- `split` (default: `train_sft`)
- `seed`
- `samples`
- `seq_len`
- `num_proc`

`awq`:

- `scheme` (commonly `W4A16` or `W4A16_ASYM`)
- `targets` (usually `['Linear']`)
- `ignore` (often includes `lm_head`)
- `n_grid` (AWQ grid search granularity)
- `cpu_offload` (`true` to reduce VRAM pressure)
- `batch_size`
- `mappings` (`default` or `none`)

## `gptq.yaml`

Top-level keys:

- `common`
- `runtime`
- `dataset`
- `gptq`
- `oneshot`

`gptq`:

- `scheme` (usually `W4A16`)
- `targets`
- `ignore`
- `block_size`
- `damp_percent`
- `act_order`

`oneshot`:

- `batch_size`
- `pad_to_max_length`

## `autoround.yaml`

Top-level keys:

- `common`
- `runtime`
- `dataset`
- `autoround`

`dataset` (AutoRound path):

- `samples`
- `seq_len`

`autoround`:

- `iters`
- `group_size`
- `batch_size`
- `device_ids`
- `enable_torch_compile`
- `ignore`
- `shuffle`

## `vlmodel.yaml` (VLM AWQ)

Used by `scripts/awq_vl.py`.

Additional VLM behavior:

- Attempts VLM detection from config/model type.
- Loads `AutoProcessor` when available.
- By default, does **not** quantize vision encoder components.

Relevant `awq` VLM knobs:

- `quantize_vision` (default behavior is effectively `false`)
- `strategy` (`group` or `channel`)
- `group_size` (used when strategy is `group`)
- `config_groups` (advanced override)

Vision components are auto-added to `ignore` when `quantize_vision` is disabled.

## `eval.yaml`

Used by `scripts/eval.py`.

Required:

- `models.base`
- `models.quant`

Common fields:

- `output_dir`
- `tasks` (list)
- `limit`
- `num_fewshot`
- `batch_size.base`
- `batch_size.quant`

Backend sections:

- `hf`: model args for baseline path (`lm_eval --model hf`)
- `vllm`: model args for quantized path (`lm_eval --model vllm`)

Notes:

- `apply_chat_template`/`fewshot_as_multiturn` are added as top-level CLI flags, not included in `model_args`.
- `vllm.extra.max_model_len` and `vllm.extra.enforce_eager` default if omitted.

## CLI Overrides

All quant scripts accept:

- `--config <yaml>`
- `--model <path-or-id>` to override `common.model`
- `--out <dir>` to override `common.out`

`awq_vl.py` also accepts:

- `--vl` (force VL mode)

## Recommended Release Defaults

- Start with lower calibration settings for sanity checks:
  - `samples: 64-128`
  - `seq_len: 512-1024`
- Increase only after baseline run completes reliably.
- Keep `ignore: ["lm_head"]` unless you have a measured reason to change.



