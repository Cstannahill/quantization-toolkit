# quant_utils.py
from __future__ import annotations
import os
import inspect
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

try:
    import yaml  # PyYAML
except Exception as e:
    yaml = None

def load_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required. Install with: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}

def deep_get(d: Dict[str, Any], key: str, default=None):
    cur = d
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur

def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def filter_kwargs(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only kwargs supported by callable_obj (class ctor or function)."""
    if kwargs is None:
        return {}
    # Pydantic v2 models expose model_fields
    fields = getattr(callable_obj, "model_fields", None)
    if isinstance(fields, dict):
        allowed = set(fields.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}

    try:
        sig = inspect.signature(callable_obj)
        allowed = set(sig.parameters.keys())
        # Allow passing **kwargs if present
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return dict(kwargs)

def apply_perf_defaults(cfg: Dict[str, Any]) -> None:
    """Reasonable speed defaults for RTX 4070 Super class GPUs."""
    perf = cfg.setdefault("runtime", {}).setdefault("perf", {})
    tf32 = perf.get("tf32", True)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # SDPA backend: prefer flash if available; fall back gracefully
    sdpa = perf.get("sdpa", "flash")  # flash|mem_efficient|math|auto
    try:
        if sdpa == "flash":
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
        elif sdpa == "mem_efficient":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
        elif sdpa == "math":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        else:
            # auto: don't touch
            pass
    except Exception:
        pass

def resolve_common(cfg: Dict[str, Any], cli_model: Optional[str]=None, cli_out: Optional[str]=None) -> Dict[str, Any]:
    common = cfg.get("common", {})
    model = cli_model or common.get("model")
    out = cli_out or common.get("out")
    if not model or not out:
        raise ValueError("Config must include common.model and common.out (or pass --model/--out).")
    return {"model": model, "out": out}
