"""pack_results.py - makes one zip with the results of a study run.

    python pack_results.py [folder]   ->  <folder name>_<date>.zip next to the folder  (results + work/*.json + versions)
"""
import datetime
import json
import os
import platform
import subprocess
import sys
import zipfile

import config as C

out = sys.argv[1] if len(sys.argv) > 1 else C.OUT_DIR
info = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), python=platform.python_version(),
            platform=platform.platform())
for name, cmd in (("ollama_version", ["ollama", "--version"]), ("ollama_list", ["ollama", "list"]),
                  ("nvidia_smi", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])):
    try:
        info[name] = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                           # noqa
        info[name] = f"not available: {e}"
os.makedirs(out, exist_ok=True)
json.dump(info, open(os.path.join(out, "machine.json"), "w", encoding="utf-8"), indent=1)
zp = os.path.join(os.path.dirname(os.path.abspath(out)), f"{os.path.basename(os.path.abspath(out))}_{datetime.date.today().isoformat()}.zip")
n = 0
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(out):
        for f in files:
            fp = os.path.join(root, f)
            z.write(fp, os.path.join("results", os.path.relpath(fp, out)))
            n += 1
    for f in sorted(os.listdir(C.WORK_DIR)):
        if f.endswith(".json"):
            z.write(os.path.join(C.WORK_DIR, f), os.path.join("work", f))
print(f"{n} result files -> {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)")
