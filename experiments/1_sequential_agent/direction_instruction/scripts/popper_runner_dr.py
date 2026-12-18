#!/usr/bin/env python3
"""DR arm (experiments/1_sequential_agent/direction_instruction/provenance/prespecified_DR.txt): the sequential agent with ONE change, a block of text added to the
prompt that asks the model to propose a falsification sub-test (popper.prompt_utils.TEST_PROPOSAL_AGENT_USER_PROMPT).

Wrapper only. The run is done by the frozen runner of the field, unchanged (job["base_runner"]: popper_ad =
experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, popper_xd = experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py, popper_nh =
experiments/1_sequential_agent/health_survey/scripts/popper_runner_nh.py): same network guard, logging, settings, aggregation and output. This wrapper
  1. imports that runner (its network guard is installed at import, before any client is imported),
  2. inserts experiments/1_sequential_agent/direction_instruction/prompts/direction_block.txt after the sentence of the framework's prompt that states the property
     of a falsification test (the framework copy on disk is not edited; the template is changed in memory only),
  3. calls the runner's main().
The block must match the hash in the job (job["direction_block_sha256"], from the frozen job lists)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

P3 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
BASE = {"popper_ad": os.path.join(P3, "experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py"),
        "popper_xd": os.path.join(P3, "experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py"),
        "popper_nh": os.path.join(P3, "experiments/1_sequential_agent/health_survey/scripts/popper_runner_nh.py")}
BLOCK_FILE = os.path.join(P3, "experiments/1_sequential_agent/direction_instruction/prompts/direction_block.txt")
ANCHOR = "if the main hypotheiss is null, then the falsification sub-hypothesis should also be null."


def patched_template(original: str, block: str) -> str:
    """The original template with the block inserted after the line that contains ANCHOR; nothing else changes."""
    assert original.count(ANCHOR) == 1, "anchor sentence not found exactly once in the framework prompt"
    assert "{" not in block and "}" not in block, "the block must not contain braces (the template is str.format-ed)"
    i = original.index("\n", original.index(ANCHOR)) + 1
    new = original[:i] + "\n" + block.strip() + "\n" + original[i:]
    assert new.replace("\n" + block.strip() + "\n", "", 1) == original
    return new


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.loads(ap.parse_args().job)
    block = open(BLOCK_FILE).read()
    sha = hashlib.sha256(block.encode()).hexdigest()
    assert job.get("direction_block_sha256") == sha, "direction block does not match the hash of the job list"
    spec = importlib.util.spec_from_file_location("dr_base_runner", BASE[job["base_runner"]])
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)                      # installs the network guard, cleans the environment
    os.environ["OPENAI_API_KEY"] = "EMPTY"               # as the runner's main() sets them, before the framework is imported
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{int(job.get('port', 8000))}/v1"
    sys.path.insert(0, runner.POPPER_DIR)
    from popper import prompt_utils as pu
    pu.TEST_PROPOSAL_AGENT_USER_PROMPT = patched_template(pu.TEST_PROPOSAL_AGENT_USER_PROMPT, block)
    os.makedirs(job["logdir"], exist_ok=True)
    json.dump({"run_id": job["run_id"], "direction_block_sha256": sha, "base_runner": job["base_runner"],
               "template_sha256": hashlib.sha256(pu.TEST_PROPOSAL_AGENT_USER_PROMPT.encode()).hexdigest()},
              open(os.path.join(job["logdir"], "direction_prompt.json"), "w"))
    return runner.main()


if __name__ == "__main__":
    sys.exit(main())
