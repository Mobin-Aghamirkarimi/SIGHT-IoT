"""Writes the prompt snapshots (only files that do not exist yet).  Run from runner/."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa
import prompts
import run_llm
from test_prompts import CONDS, pick_rows

wo, meta, cfg = run_llm.load_cell("greenhouse", "chronic")
os.makedirs(conftest.SNAP, exist_ok=True)
for which, row in pick_rows(wo).items():
    for c in CONDS:
        fp = os.path.join(conftest.SNAP, f"chronic_{which}_{c}.txt")
        if not os.path.exists(fp):
            open(fp, "w", encoding="utf-8", newline="\n").write(prompts.build_prompt(row, c, cfg))
            print("written", fp)
