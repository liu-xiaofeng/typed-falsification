#!/usr/bin/env python3
"""NI arm T: execute the compiled typed records on their datasets with the FROZEN executor
(typed_falsification/scripts/execute_runs.py, unchanged; only the units file differs). Aggregates only.
usage: ni_execute.py <units.jsonl> <exp> [<exp> ...]   -> typed_falsification/results/exec_<exp>.csv"""
import sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
import execute_runs  # noqa: E402  (frozen)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    execute_runs.main(sys.argv[2:], units_file=Path(sys.argv[1]).resolve())
