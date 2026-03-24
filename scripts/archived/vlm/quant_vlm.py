"""scripts/quant_vlm.py

VLM -> LM-only AutoRound quantization.

This is *deliberately* the same as your working autoround_yaml.py:
- same build_modifier()
- same get_dataset(...) usage
- same oneshot(...) call shape

The only differences:
- we load a VLM with model_loader.load_vlm_or_llm
- we extract its language submodule with model_loader.get_language_submodule
- we pass processor=tokenizer into oneshot to stop llmcompressor from trying
  to AutoProcessor.from_pretrained() (which triggers torchvision/video deps)
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from transformers import AutoTokenizer

from auto_round.calib_dataset import get_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier

from quant_utils import (
    load_yaml,
    resolve_common,
    apply_perf_defaults,
    filter_kwargs,
    deep_get,
)


def patch_autoround_pretrain_wrapper():
    """AutoRound can switch into MLLM mode for some text submodules (e.g. Qwen3VLTextModel)
    and then wrap the model in an internal `_PretrainModelWrapper` which (in some versions)
    does not expose `.config`. That crashes inside AutoRound's MLLM compressor.

    This monkeypatch makes the wrapper forward `.config` to the wrapped model.
    """

    try:
        import auto_round.utils.model as ar_model  # type: ignore
    except Exception:
        return

    wrapper_cls = getattr(ar_model, "_PretrainModelWrapper", None)
    if wrapper_cls is None:
        return

    # Only patch if missing
    if hasattr(wrapper_cls, "config"):
        return

    def _get_config(self):
        inner = getattr(self, "model", None)
        if inner is None:
            inner = getattr(self, "_model", None)
        return getattr(inner, "config", None)

    try:
        wrapper_cls.config = property(_get_config)  # type: ignore[attr-defined]
    except Exception:
        pass


from model_loader import load_vlm_or_llm, get_language_submodule


def build_modifier(cfg: Dict[str, Any]) -> AutoRoundModifier:
    """Exactly the same AutoRoundModifier build logic as your working autoround_yaml.py."""
    ar = cfg.get("autoround", {}) or {}
    group_size = int(ar.get("group_size", 128))

    candidate_kwargs = {
        "iters": int(ar.get("iters", 80)),
        "batch_size": int(ar.get("batch_size", 4)),
        "enable_torch_compile": bool(ar.get("enable_torch_compile", False)),
        "ignore": ar.get("ignore", ["lm_head"]),
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": group_size,
                },
            }
        },
    }

    device_ids = ar.get("device_ids", None)
    if device_ids is not None:
        candidate_kwargs["device_ids"] = device_ids

    safe_kwargs = filter_kwargs(AutoRoundModifier, candidate_kwargs)
    return AutoRoundModifier(**safe_kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to vlmodel.yaml")
    ap.add_argument("--model", default=None, help="Override common.model")
    ap.add_argument("--out", default=None, help="Override common.out")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    apply_perf_defaults(cfg)
    common = resolve_common(cfg, cli_model=args.model, cli_out=args.out)

    out_dir = common["out"]
    os.makedirs(out_dir, exist_ok=True)

    # Runtime flags
    trust_remote = bool(deep_get(cfg, "runtime.trust_remote_code", True))
    device_map = deep_get(cfg, "runtime.device_map", "auto")
    dtype = deep_get(cfg, "runtime.dtype", "auto")

    # Tokenizer (text only)
    tok_cfg = deep_get(cfg, "runtime.tokenizer", {}) or {}
    tokenizer = AutoTokenizer.from_pretrained(
        common["model"],
        use_fast=tok_cfg.get("use_fast", True),
        fix_mistral_regex=tok_cfg.get("fix_mistral_regex", True),
        trust_remote_code=trust_remote,
    )

    # Load model (VLM or LLM) WITHOUT processor
    model, _processor, is_vlm = load_vlm_or_llm(
        common["model"],
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote,
        low_cpu_mem_usage=True,
        load_processor=False,
    )

    if is_vlm:
        print(
            "[vlm] Detected VLM config. Extracting language submodule for quantization."
        )
        lm, lm_attr = get_language_submodule(model)
        print(f"[vlm] language submodule: {lm_attr}")
    else:
        lm = model

    # Patch AutoRound internal wrapper to expose `.config` (prevents crash in MLLM mode)
    patch_autoround_pretrain_wrapper()

    # ---- AutoRound + VLM gotcha ----
    # AutoRound tries to auto-detect "MLLM" (multimodal) models. For Qwen3-VL this
    # can force AutoRound into MLLM mode even though we're passing ONLY the
    # language submodule. In MLLM mode AutoRound may wrap the model in an internal
    # wrapper that expects `.config` and crashes.
    #
    # We force *LLM mode* by:
    #   1) giving the LM a valid local `name_or_path` (so it doesn't hit Hub validators)
    #   2) overriding the LM config's `model_type` to a non-multimodal value
    #   3) pointing `name_or_path` at a tiny local stub folder with model_type="llama"
    #
    # This keeps the quantization strictly on the text stack.
    stub_dir = Path(out_dir) / "_autoround_stub"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "config.json").write_text(
        json.dumps({"model_type": "llama"}), encoding="utf-8"
    )

    # Ensure AutoRound sees a real local path.
    setattr(lm, "name_or_path", str(stub_dir))

    # Also make the LM config look like a normal LLM to avoid MLLM heuristics.
    if hasattr(lm, "config"):
        try:
            lm.config._name_or_path = str(stub_dir)
        except Exception:
            pass
        try:
            lm.config.model_type = "llama"
        except Exception:
            pass

    # Match working script behavior
    try:
        lm.eval()
    except Exception:
        pass
    if hasattr(lm, "config"):
        try:
            lm.config.use_cache = False
        except Exception:
            pass

    # Calibration dataset (same as working script)
    n_samples = int(deep_get(cfg, "dataset.samples", 128))
    seq_len = int(deep_get(cfg, "dataset.seq_len", 1024))
    shuffle = bool(deep_get(cfg, "autoround.shuffle", False))

    ds = get_dataset(tokenizer=tokenizer, seqlen=seq_len, nsamples=n_samples)

    recipe = build_modifier(cfg)

    oneshot_kwargs = dict(
        model=lm,
        dataset=ds,
        recipe=recipe,
        output_dir=out_dir,
        max_seq_length=seq_len,
        num_calibration_samples=n_samples,
        shuffle_calibration_samples=shuffle,
        # *** critical: prevents llmcompressor from trying to AutoProcessor ***
        processor=tokenizer,
    )
    oneshot_kwargs = filter_kwargs(oneshot, oneshot_kwargs)

    oneshot(**oneshot_kwargs)

    # Save compressed-tensors so vLLM can load
    lm.save_pretrained(out_dir, save_compressed=True, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    gs = deep_get(cfg, "autoround.group_size", 128)
    print(f"\n✅ Saved AutoRound INT4 (W4A16, group={gs}) LM-only to: {out_dir}")


if __name__ == "__main__":
    main()
