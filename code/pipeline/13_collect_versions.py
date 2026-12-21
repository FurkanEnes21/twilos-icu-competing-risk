"""Collect software and model versions for the manuscript (no patient data).
Run from C:\\Users\\Lenovo\\Desktop\\ICU_LoS\\Code :  python jbi\\13_collect_versions.py
Writes jbi\\res\\software_versions.json
"""
import json, platform, subprocess, sys
from importlib import metadata
from pathlib import Path

out = {"python": sys.version.split()[0], "os": platform.platform()}
pk = {}
for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch", "pyarrow",
             "statsmodels", "matplotlib", "requests"]:
    try:
        pk[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        pk[name] = None
out["packages"] = pk

try:
    import torch
    out["cuda_available"] = torch.cuda.is_available()
    out["torch_cuda"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception as e:
    out["torch_error"] = str(e)

def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (r.stdout or r.stderr).strip()
    except Exception as e:
        return f"ERROR: {e}"

out["ollama_version"] = run(["ollama", "--version"])
out["ollama_list"] = run(["ollama", "list"])
out["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])

p = Path(__file__).resolve().parent / "res" / "software_versions.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
print("\nWritten:", p)
