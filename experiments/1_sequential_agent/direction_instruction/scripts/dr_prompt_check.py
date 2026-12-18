#!/usr/bin/env python3
"""DR: does the direction block reach the model? For every run that has a log, find the logged requests that carry the
framework's test-design prompt and test whether each contains the whole block. Prints counts only (no text of any run).
usage: dr_prompt_check.py [exp ...]      default: all experiments of the arm"""
import json
import sys
from pathlib import Path

DR = Path(__file__).resolve().parents[1]
BLOCK = (DR / "prompts/direction_block.txt").read_text().strip()
MARK = "your goal is to propose a novel falsification test"


def text_of(req):
    out = []
    for m in (req.get("messages") or []):
        c = m.get("content")
        out.append(c if isinstance(c, str) else json.dumps(c))
    return "\n".join(out)


def main():
    exps = sys.argv[1:] or [p.name for p in sorted((DR / "logs").glob("dr_q38_*"))]
    for e in exps:
        runs = with_req = req = req_block = marker = 0
        for d in sorted((DR / "logs" / e).glob("*")):
            f = d / "llm_calls.jsonl"
            if not f.exists():
                continue
            runs += 1
            marker += (d / "direction_prompt.json").exists()
            k = kb = 0
            for line in open(f):
                try:
                    t = text_of(json.loads(line).get("request") or {})
                except Exception:  # noqa: BLE001  (line being written)
                    continue
                if MARK in t:
                    k += 1
                    kb += BLOCK in t
            with_req += k > 0
            req += k
            req_block += kb
        print(f"{e}: runs with a log {runs}; wrapper marker present {marker}; runs with a test-design request {with_req}; "
              f"test-design requests {req}, of which with the whole block {req_block}")


if __name__ == "__main__":
    main()
