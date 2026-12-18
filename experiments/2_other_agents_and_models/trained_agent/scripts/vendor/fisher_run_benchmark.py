"""Run Fisher-R1 on P-Bench with an API endpoint and a persistent R session."""
import argparse
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
TASK_DATA_DIR = REPO_ROOT / "data" / "pbench" / "tasks"

SYSTEM_PROMPT = """\
You are a statistician working through a hypothesis-testing task in a multi-turn loop. \
The dataset is pre-loaded as `data` (a data.frame). Do not load it yourself.

On every turn, write exactly one of the following structures and then STOP:

1. An intermediate analysis turn:
<think>
your reasoning about the data, assumptions, and the next analysis step
</think>
<code>
one block of R code (use cat() or print() to display results)
</code>

2. A final answer turn (no code):
<think>
brief summary of what you learned
</think>
<answer>
1. **Analysis summary**: key EDA findings, assumption check results, method choice and rationale.
2. **Results interpretation**: effect estimate, direction, magnitude, p-value, confidence interval.

FINAL ANSWER:
- Treatment effect: [number]
- P-value: [exact number]
- 95% CI: [lower, upper]
- Conclusion: [Reject H0 / Fail to reject H0] at alpha = 0.05
</answer>

Rules:
- After each <code> block, the runtime will reply with <observation>...</observation> containing the R stdout. Read it before writing the next turn.
- Do NOT write more than one <code> block per turn. Do NOT write <observation> yourself.
- Do NOT print raw data values, unique values, or large vectors. Use dim(), colnames(), and class() to inspect data.
- If your code produces an error, read the message carefully and fix the root cause before retrying.
- Only emit <answer> on the very last turn, and only after you have verified the numerical results from <observation>.
- In the FINAL ANSWER, report exactly one task-level P-value for the primary requested hypothesis or treatment effect.
- If you computed multiple coefficients or tests, choose the single p-value that directly answers the task and report only that one in `P-value:`.
- Report the exact numeric p-value in decimal or scientific notation. Do NOT use inequalities such as `< 0.001` or `p < 0.05`.
"""


class RSession:
    """Persistent R process with the task dataset pre-loaded as `data`."""

    def __init__(self, data_csv_path):
        self._out_fd, self._out_path = tempfile.mkstemp(suffix=".Rout")
        os.close(self._out_fd)
        self.proc = subprocess.Popen(
            ["R", "--no-save", "--no-restore", "--quiet", "--slave"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # R can emit package/startup diagnostics outside sink().  Keeping a
            # separate, unread stderr pipe can eventually block the process.
            stderr=subprocess.STDOUT,
        )
        self._send(f'.__out_path__ <- "{self._out_path}"\n')
        self._send(f'data <- read.csv("{data_csv_path}")\n')
        self._send('cat("__READY__\\n")\n')
        try:
            self._wait_for("__READY__", timeout=180)
        except Exception:
            self.close()
            raise

    def _send(self, code):
        self.proc.stdin.write(code.encode())
        self.proc.stdin.flush()

    def _wait_for(self, marker, timeout=120):
        import select

        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"R execution timed out after {timeout} seconds")
            ready, _, _ = select.select(
                [self.proc.stdout], [], [], min(remaining, 0.5)
            )
            if ready:
                raw = self.proc.stdout.readline()
                if not raw:
                    raise RuntimeError("R session terminated unexpectedly")
                if marker.encode() in raw:
                    return

    def execute(self, code, timeout=120):
        """Execute R code and return (success, stdout)."""
        if self.proc.poll() is not None:
            return False, "R session has terminated."

        fd, code_path = tempfile.mkstemp(suffix=".R")
        with os.fdopen(fd, "w") as handle:
            handle.write(code)

        marker = f"__DONE_{uuid.uuid4().hex}__"
        wrapped = (
            '.__con__ <- file(.__out_path__, open="w")\n'
            'sink(.__con__)\n'
            'sink(.__con__, type="message")\n'
            f'tryCatch(eval(parse(file="{code_path}")), '
            'error = function(e) cat("R_ERROR:", conditionMessage(e), "\\n"))\n'
            'sink(type="message")\n'
            'sink()\n'
            'close(.__con__)\n'
            f'cat("{marker}\\n")\n'
        )
        try:
            self._send(wrapped)
            self._wait_for(marker, timeout=timeout)
        except BrokenPipeError:
            return False, "R session pipe broken."
        finally:
            try:
                os.unlink(code_path)
            except OSError:
                pass

        try:
            output = Path(self._out_path).read_text().strip()
        except FileNotFoundError:
            output = ""
        success = "R_ERROR:" not in output
        return success, output if output else "(no output)"

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"q()\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        try:
            os.unlink(self._out_path)
        except OSError:
            pass


def truncate_output(text, max_chars=2000):
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    removed = len(text) - max_chars
    return f"{text[:keep]}\n\n... [truncated {removed} chars] ...\n\n{text[-keep:]}"


def discover_tasks(task_data_dir, category=None):
    """Find tasks under <category>/<task_name>."""
    tasks = []
    for category_dir in sorted(Path(task_data_dir).iterdir()):
        if not category_dir.is_dir() or (category and category_dir.name != category):
            continue
        for task_dir in sorted(category_dir.iterdir()):
            required = ("question.txt", "dataset.csv", "answer_key.json")
            if task_dir.is_dir() and all((task_dir / name).is_file() for name in required):
                tasks.append((f"{category_dir.name}/{task_dir.name}", task_dir))
    return tasks


def build_user_prompt(task_dir):
    """Build the user prompt from the task's public question file."""
    question_path = task_dir / "question.txt"
    if not question_path.is_file():
        raise FileNotFoundError(f"Missing task question: {question_path}")
    question = question_path.read_text().strip()
    return (
        f"## Research Question\n{question}\n\n"
        "## Dataset\nThe dataset has been pre-loaded as `data`."
    )


def _extract_final_answer(trajectory):
    """Extract the conclusion and p-value from the final answer."""
    for turn in reversed(trajectory):
        content = turn.get("content", "")
        if not content:
            continue

        answer_match = re.search(r"<answer>(.*?)</answer>", content, re.I | re.S)
        final_match = re.search(r"FINAL\s+ANSWER\s*:\s*(.*)$", content, re.I | re.S)
        if not answer_match and not final_match:
            # Intermediate reasoning can discuss either conclusion.  It is not
            # a parseable terminal report and must count as incorrect.
            continue

        scope = answer_match.group(1) if answer_match else final_match.group(1)
        nested_final = re.search(r"FINAL\s+ANSWER\s*:\s*(.*)$", scope, re.I | re.S)
        if nested_final:
            scope = nested_final.group(1)

        result = {}
        if re.search(r"Fail to reject", scope, re.IGNORECASE):
            result["conclusion"] = "Fail to reject H0"
        elif re.search(r"Reject\s*H0", scope, re.IGNORECASE):
            result["conclusion"] = "Reject H0"

        p_candidates = re.findall(
            r"P-value[:\s]*([<>]?\s*[0-9]+\.?[0-9]*(?:[eE][+-]?[0-9]+)?)",
            scope,
            re.IGNORECASE,
        )
        for candidate in reversed(p_candidates):
            candidate = candidate.strip()
            if candidate.startswith(("<", ">")):
                continue
            try:
                p_value = float(candidate)
            except ValueError:
                continue
            if 0 <= p_value <= 1:
                result["p_value"] = p_value
                break

        return result
    return {}


def _save_result(task_id, trajectory, output_dir):
    """Save one task trajectory and its parsed final answer."""
    out_dir = output_dir / task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    predicted = _extract_final_answer(trajectory)
    result = {
        "task_id": task_id,
        "predicted": predicted,
        "trajectory": trajectory,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))

    conclusion = predicted.get("conclusion", "N/A")
    p_value = f"{predicted['p_value']:.4g}" if "p_value" in predicted else "N/A"
    logger.info("[%s] Done. Conclusion=%s, p=%s", task_id, conclusion, p_value)
    return result


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_r_code",
        "description": (
            "Execute R code with the task's dataset pre-loaded as `data`. "
            "Variables persist across calls. Use cat() or print() to see results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "R code to execute; the dataset is available as `data`.",
                }
            },
            "required": ["code"],
        },
    },
}

_CODE_RE = re.compile(r"<code>(.*?)</code>", re.DOTALL)


def _extract_code(content):
    match = _CODE_RE.search(content)
    return match.group(1).strip() if match else None


def _restore_stop_tag(content):
    """Restore a stop string omitted by an OpenAI-compatible endpoint."""
    if content.count("<code>") > content.count("</code>"):
        return content + "</code>"
    if content.count("<answer>") > content.count("</answer>"):
        return content + "</answer>"
    return content


def _render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tools=[TOOL_SCHEMA],
        enable_thinking=False,
        add_generation_prompt=True,
        tokenize=False,
    )


def run_task_rl_vllm(task_id, task_dir, client, served_model_name, tokenizer, output_dir,
                     max_turns, temperature, top_p, max_new_tokens):
    out_dir = output_dir / task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "result.json"
    if result_file.exists():
        logger.info("[%s] Already done, skipping.", task_id)
        return json.loads(result_file.read_text())

    logger.info("[%s] Starting...", task_id)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(task_dir)},
    ]
    trajectory = []

    r_session = RSession(str(task_dir / "dataset.csv"))
    try:
        for turn in range(1, max_turns + 1):
            text = _render_prompt(tokenizer, messages)

            try:
                resp = client.completions.create(
                    model=served_model_name,
                    prompt=text,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=["</code>", "</answer>"],
                )
            except Exception as e:
                raise RuntimeError(f"API error on turn {turn}: {e}") from e

            ch = resp.choices[0]
            response_text = ch.text or ""
            stop_tok = getattr(ch, "stop_reason", None)
            if stop_tok in ("</code>", "</answer>") and not response_text.endswith(stop_tok):
                response_text = response_text + stop_tok
            elif getattr(ch, "finish_reason", None) == "stop":
                # Standard OpenAI-compatible responses may report only that a
                # stop string matched, without returning which string it was.
                response_text = _restore_stop_tag(response_text)

            turn_data = {
                "turn": turn,
                "role": "assistant",
                "content": response_text.strip(),
            }

            code = _extract_code(response_text)
            answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.I | re.S)
            final_answer_match = re.search(r"FINAL\s+ANSWER\s*:", response_text, re.I)

            if code:
                processed = response_text.split("</code>")[0] + "</code>"
                messages.append({"role": "assistant", "content": processed})
                turn_data["content"] = processed.strip()

                success, stdout = r_session.execute(code)
                body = truncate_output(stdout) if success else f"R_ERROR: {truncate_output(stdout)}"
                obs_text = f"<observation>\n{body}\n</observation>"
                messages.append({"role": "tool", "content": obs_text})

                turn_data["r_code"] = code
                turn_data["r_output"] = stdout
                trajectory.append(turn_data)
                continue

            if answer_match or final_answer_match:
                if answer_match:
                    processed = response_text.split("</answer>")[0] + "</answer>"
                else:
                    processed = response_text
                messages.append({"role": "assistant", "content": processed})
                turn_data["content"] = processed.strip()
                trajectory.append(turn_data)
                logger.info("[%s] Final answer at turn %d.", task_id, turn)
                break

            messages.append({"role": "assistant", "content": response_text})
            trajectory.append(turn_data)
            logger.info("[%s] No code / no answer at turn %d — stopping.", task_id, turn)
            break
        else:
            logger.warning("[%s] Max turns (%d) reached.", task_id, max_turns)
    finally:
        r_session.close()

    return _save_result(task_id, trajectory, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Run Fisher-R1 on P-Bench")
    parser.add_argument("--model", type=str, required=True,
                        help="HF model path (used for tokenizer.apply_chat_template).")
    parser.add_argument("--served-model-name", type=str, default=None,
                        help="Name exposed by the API. Defaults to --model.")
    parser.add_argument("--base-url", type=str, required=True,
                        help="OpenAI-compatible API base URL")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--task-data-dir", type=str, default=None,
                        help="Override task root dir (default: data/pbench/tasks)")
    args = parser.parse_args()
    task_data_dir = Path(args.task_data_dir) if args.task_data_dir else TASK_DATA_DIR
    if not task_data_dir.is_dir():
        raise SystemExit(f"Task directory not found: {task_data_dir}")

    served = args.served_model_name or args.model

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w") as f:
        json.dump({**vars(args), "backend": "openai_compatible"}, f, indent=2)

    if args.tasks:
        task_list = []
        for t in args.tasks.split(","):
            t = t.strip()
            p = task_data_dir / t
            if p.is_dir():
                task_list.append((t, p))
            else:
                logger.warning("Task not found: %s", t)
    else:
        task_list = discover_tasks(task_data_dir, category=args.category)
    if not task_list:
        raise SystemExit("No matching tasks found")

    logger.info("Running %d tasks | model=%s | base_url=%s | parallel=%d",
                len(task_list), args.model, args.base_url, args.parallel)

    from transformers import AutoTokenizer
    from openai import OpenAI
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    client = OpenAI(
        base_url=args.base_url,
        api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
        timeout=600,
        max_retries=3,
    )

    def run_one(item):
        task_id, task_dir = item
        try:
            return run_task_rl_vllm(
                task_id, task_dir, client, served, tokenizer, output_dir,
                max_turns=args.max_turns,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
            )
        except Exception as e:
            logger.error("[%s] FATAL: %s", task_id, e)
            return None

    start = time.time()
    failures = 0
    if args.parallel == 1:
        for i, item in enumerate(task_list, 1):
            if run_one(item) is None:
                failures += 1
            if i % 5 == 0:
                logger.info("Progress %d/%d (%.1f min)", i, len(task_list), (time.time() - start) / 60)
    else:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = {pool.submit(run_one, item): item[0] for item in task_list}
            done = 0
            for fut in as_completed(futures):
                done += 1
                if fut.result() is None:
                    failures += 1
                if done % 10 == 0:
                    logger.info("Progress %d/%d (%.1f min)", done, len(task_list), (time.time() - start) / 60)

    if failures:
        raise SystemExit(f"{failures} task(s) failed; rerun to resume them")
    logger.info("Done. %d tasks in %.1f min.", len(task_list), (time.time() - start) / 60)


if __name__ == "__main__":
    main()
