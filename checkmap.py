python - <<'PY'
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu", torch_dtype="auto")
attn = m.model.layers[0].self_attn
print("v_proj:", attn.v_proj.weight.shape)
print("o_proj:", attn.o_proj.weight.shape)
PY