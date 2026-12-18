#!/usr/bin/env python3
"""Build experiments/3_record_checks/extended_grammar/prompts/system_XG.txt = experiments/1_sequential_agent/social_science_and_genetics/coverage/prompts/system_cov.txt (verbatim, the original-grammar prompt)
+ prompts/extension_XG.txt + rendered worked examples (scripts/xg_examples.py; dev units or invented) + output reminder.
Also copies system_cov.txt unchanged to prompts/system_original.txt. Prints sha256 of both."""
import hashlib
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
from xg_examples import render  # noqa: E402

COV_PROMPT = XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage/prompts/system_cov.txt"
TAIL = """
=====
OUTPUT (unchanged)
Return exactly one JSON object in a ```json code block:
{"atomic_claims": [{"text": "<atomic claim>", "class": "T" | "U-dict" | "U-form" | "U-vague", "reason": "<code, or null for T>", "table": "<table name, T only>", "record": <one record of the base grammar or of the extension, T only; null otherwise>}], "note": "<one short sentence, optional>"}
"""


def main():
    base = COV_PROMPT.read_text()
    ext = (XG / "prompts/extension_XG.txt").read_text()
    out = base.rstrip("\n") + "\n\n" + ext + render() + "\n" + TAIL
    (XG / "prompts/system_XG.txt").write_text(out)
    shutil.copyfile(COV_PROMPT, XG / "prompts/system_original.txt")
    for f in ("system_original.txt", "system_XG.txt"):
        b = (XG / "prompts" / f).read_bytes()
        print(f, len(b), "bytes, sha256", hashlib.sha256(b).hexdigest())


if __name__ == "__main__":
    main()
