python - <<'PY'
import json
from pathlib import Path

p = Path("config.json")
data = json.loads(p.read_text())

def scrub(x):
    if isinstance(x, dict):
        x.pop("scale_dtype", None)
        x.pop("zp_dtype", None)
        for v in x.values():
            scrub(v)
    elif isinstance(x, list):
        for v in x:
            scrub(v)
scrub(data)
p.write_text(json.dumps(data, indent=2))
print("Patched config.json (removed scale_dtype / zp_dtype)")
PY
