#!/usr/bin/env python3
"""Print sha256 of every file the XG analysis depends on (for the prereg freeze block)."""
import hashlib
from pathlib import Path

XG = Path(__file__).resolve().parents[1]
FILES = ["split.json", "scripts/xg_split.py", "scripts/xg_units.py", "scripts/typed_core_xg.py", "scripts/xg_examples.py",
         "scripts/xg_build_prompt.py", "scripts/xg_annotate.py", "scripts/xg_worker.sbatch", "scripts/xg_execute.py",
         "scripts/xg_analyze.py", "scripts/xg_gates.py", "prompts/extension_XG.txt", "prompts/system_XG.txt",
         "prompts/system_original.txt", "results/gates.txt", "../experiments/1_sequential_agent/social_science_and_genetics/coverage/scripts/typed_core_db.py",
         "../experiments/1_sequential_agent/social_science_and_genetics/coverage/items.jsonl"]
for f in FILES:
    p = XG / f
    print(f"  {hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'MISSING':64s}  experiments/3_record_checks/extended_grammar/{f}")
