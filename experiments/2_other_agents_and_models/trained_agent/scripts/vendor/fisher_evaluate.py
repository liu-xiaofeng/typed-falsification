"""Compute the P-Bench metrics."""

import argparse
import json
import math
import statistics
from pathlib import Path

from scipy.stats import norm


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASK_DIR = REPO_ROOT / "data" / "pbench" / "tasks"
SPLITS = ("Easy", "Hard")
STRICT_THRESHOLD = 0.5
P_VALUE_FLOOR = 2.2e-16
ALPHA = 0.05


def normalize_conclusion(value):
    if not value:
        return None
    value = str(value).lower()
    if "fail to reject" in value:
        return "Fail to reject H0"
    if "reject" in value:
        return "Reject H0"
    return None


DECISION_TO_CONCLUSION = {"reject": "Reject H0", "fail_to_reject": "Fail to reject H0"}


def p_to_z(p_value):
    # Floor every p-value so that an exact 0 and any value below machine
    # precision map to the same z; without the floor, 1 - p/2 underflows to 1.0
    # for tiny positive p and the transform becomes asymmetric around zero.
    p_value = float(p_value)
    if not math.isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError(f"p-value must be finite and in [0, 1], got {p_value!r}")
    p_value = max(p_value, P_VALUE_FLOOR)
    if p_value >= 1:
        return 0.0
    return min(float(norm.ppf(1 - p_value / 2)), 10.0)


def discover_tasks(task_dir):
    """Each task ships answer_key.json = {"p_value": <float>,
    "decision": "reject" | "fail_to_reject"} (decision is the verdict at
    alpha = 0.05); the Easy/Hard assignment lives in ../splits.json."""
    splits = json.loads((Path(task_dir).parent / "splits.json").read_text())
    tasks = {}
    for answer_path in sorted(Path(task_dir).glob("*/*/answer_key.json")):
        task_id = "/".join(answer_path.parts[-3:-1])
        difficulty = splits.get(task_id)
        if difficulty not in SPLITS:
            raise ValueError(f"No split assignment for {task_id}: {difficulty!r}")
        key = json.loads(answer_path.read_text())
        if key["decision"] not in DECISION_TO_CONCLUSION:
            raise ValueError(f"Invalid decision for {task_id}: {key['decision']!r}")
        tasks[task_id] = {
            "difficulty": difficulty,
            "p_value": float(key["p_value"]),
            "decision": key["decision"],
        }
    if not tasks:
        raise ValueError(f"No tasks found under {task_dir}")
    return tasks


def load_run(results_dir, tasks):
    outcomes = {}
    for task_id, task in tasks.items():
        result_path = results_dir / task_id / "result.json"
        if not result_path.is_file():
            outcomes[task_id] = (False, False)
            continue

        try:
            result = json.loads(result_path.read_text())
        except (OSError, json.JSONDecodeError):
            outcomes[task_id] = (False, False)
            continue

        predicted = result.get("predicted") or {}
        predicted_conclusion = normalize_conclusion(predicted.get("conclusion"))
        raw = predicted_conclusion == DECISION_TO_CONCLUSION[task["decision"]]

        strict = False
        predicted_p = predicted.get("p_value")
        if raw and predicted_p is not None:
            try:
                strict = abs(p_to_z(predicted_p)
                             - p_to_z(task["p_value"])) < STRICT_THRESHOLD
            except (TypeError, ValueError):
                pass

        outcomes[task_id] = (raw, strict)
    return outcomes


def score_split(task_ids, runs):
    raw_rates = []
    strict_rates = []
    for run in runs:
        raw_rates.append(sum(run[task_id][0] for task_id in task_ids) / len(task_ids))
        strict_rates.append(sum(run[task_id][1] for task_id in task_ids) / len(task_ids))

    return {
        "n_tasks": len(task_ids),
        "raw_pass_at_1": statistics.mean(raw_rates),
        "raw_pass_at_1_std": statistics.stdev(raw_rates),
        "raw_pass_at_3": sum(
            any(run[task_id][0] for run in runs) for task_id in task_ids
        ) / len(task_ids),
        "strict_pass_at_1": statistics.mean(strict_rates),
        "strict_pass_at_1_std": statistics.stdev(strict_rates),
        "strict_pass_at_3": sum(
            any(run[task_id][1] for run in runs) for task_id in task_ids
        ) / len(task_ids),
        "raw_per_run": raw_rates,
        "strict_per_run": strict_rates,
    }


def evaluate(result_dirs, task_dir):
    if len(result_dirs) != 3:
        raise ValueError("P-Bench pass@1/pass@3 evaluation requires exactly three runs")
    for result_dir in result_dirs:
        if not result_dir.is_dir():
            raise ValueError(f"Results directory not found: {result_dir}")

    tasks = discover_tasks(task_dir)
    runs = [load_run(result_dir, tasks) for result_dir in result_dirs]
    return {
        split: score_split(
            [
                task_id
                for task_id, task in tasks.items()
                if task["difficulty"] == split
            ],
            runs,
        )
        for split in SPLITS
    }


def print_report(report):
    print(f"Strict: correct conclusion and |delta z| < {STRICT_THRESHOLD}")
    print()
    print(f"{'Split':<6} {'N':>4}  {'Raw pass@1':>16} {'Raw pass@3':>10}  "
          f"{'Strict pass@1':>19} {'Strict pass@3':>13}")
    print("-" * 78)
    for split in SPLITS:
        row = report[split]
        raw_1 = f"{100 * row['raw_pass_at_1']:.1f} +/- {100 * row['raw_pass_at_1_std']:.1f}"
        strict_1 = (
            f"{100 * row['strict_pass_at_1']:.1f} +/- "
            f"{100 * row['strict_pass_at_1_std']:.1f}"
        )
        print(
            f"{split:<6} {row['n_tasks']:>4}  {raw_1:>16} "
            f"{100 * row['raw_pass_at_3']:>9.1f}%  {strict_1:>19} "
            f"{100 * row['strict_pass_at_3']:>12.1f}%"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Score three independent P-Bench runs"
    )
    parser.add_argument("results_dir", nargs=3, type=Path)
    parser.add_argument("--task-data-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--out", type=Path, help="Write the metrics as JSON")
    args = parser.parse_args()

    report = evaluate(args.results_dir, args.task_data_dir)
    print_report(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
