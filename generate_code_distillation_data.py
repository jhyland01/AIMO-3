"""
Generate Code-Augmented Math Distillation Dataset
==================================================

Generates a dataset of (question, reasoning, working Python code, answer) examples
by running Mistral Small 4 through the vLLM server with tool-calling code execution.

This follows the distillation approach from:
  https://github.com/rasbt/reasoning-from-scratch/tree/main/ch08

But extends it with CODE EXECUTION traces — the model thinks, writes Python,
executes it in a Jupyter kernel, reads the result, and produces a verified answer.

Dataset Format (per example):
{
    "problem": "...",
    "gtruth_answer": "...",
    "messages": [ ... multi-turn chat with tool calls ... ],
    "code_blocks": ["..."],
    "code_outputs": ["..."],
    "predicted_answer": 42,
    "correct": true,
    "thinking": "...",
    "num_tool_calls": 2,
    "total_tokens": 1234
}

Usage:
    # With vLLM server already running (from notebook):
    python generate_code_distillation_data.py \
        --math_json math_problems.json \
        --dataset_size 500 \
        --out_file code_distill_data.json

    # Or point to a different vLLM server:
    python generate_code_distillation_data.py \
        --base_url http://localhost:8000/v1 \
        --math_json math_problems.json \
        --out_file code_distill_data.json

    # Use HuggingFace MATH dataset directly:
    python generate_code_distillation_data.py \
        --hf_dataset rasbt/math_full_minus_math500 \
        --dataset_size 1000 \
        --out_file code_distill_data.json

    # Resume an interrupted run:
    python generate_code_distillation_data.py \
        --math_json math_problems.json \
        --out_file code_distill_data.json \
        --resume
"""

import argparse
import json
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

from jupyter_client import KernelManager
from openai import OpenAI
from transformers import PreTrainedTokenizerFast


# ---------------------------------------------------------------------------
# Configuration defaults (matching the competition notebook)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a world-class International Mathematical Olympiad (IMO) competitor. "
    "The final answer must be a non-negative integer between 0 and 99999. "
    "Always write Python code to verify your mathematical reasoning before answering. "
    "You must place the final integer answer inside \\boxed{}."
)

TOOL_PROMPT = (
    "Use this tool to execute Python code. The environment is a stateful "
    "Jupyter notebook. You must use print() to output results."
)

PREFERENCE_PROMPT = (
    "Write Python code using `math`, `numpy`, or `sympy` to solve and verify the problem."
)

TOOL_DEFINITION = [{
    "type": "function",
    "function": {
        "name": "python",
        "description": TOOL_PROMPT,
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute in a Jupyter notebook environment"
                }
            },
            "required": ["code"]
        }
    }
}]


# ---------------------------------------------------------------------------
# Sandbox for executing Python code
# ---------------------------------------------------------------------------

class Sandbox:
    _port_counter = 50000
    _lock = threading.Lock()

    def __init__(self, timeout: float = 30.0):
        self._timeout = timeout
        with Sandbox._lock:
            base = Sandbox._port_counter
            Sandbox._port_counter += 5

        env = os.environ.copy()
        env["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
        env["PYTHONWARNINGS"] = "ignore"
        env["MPLBACKEND"] = "Agg"

        self._km = KernelManager()
        self._km.shell_port = base
        self._km.iopub_port = base + 1
        self._km.stdin_port = base + 2
        self._km.hb_port = base + 3
        self._km.control_port = base + 4
        self._km.start_kernel(env=env, extra_arguments=["--Application.log_level=CRITICAL"])

        self._client = self._km.blocking_client()
        self._client.start_channels()
        self._client.wait_for_ready(timeout=self._timeout)

        self.execute(
            "import math\nimport numpy\nimport sympy\n"
            "import itertools\nimport collections\nimport mpmath\n"
            "mpmath.mp.dps = 64\n"
        )

    def execute(self, code: str, timeout: float | None = None) -> str:
        client = self._client
        effective_timeout = timeout or self._timeout

        msg_id = client.execute(code, store_history=True, allow_stdin=False, stop_on_error=False)

        stdout_parts, stderr_parts = [], []
        start = time.time()

        while True:
            if time.time() - start > effective_timeout:
                self._km.interrupt_kernel()
                return f"[ERROR] Execution timed out after {effective_timeout}s"

            try:
                msg = client.get_iopub_msg(timeout=1.0)
            except queue.Empty:
                continue

            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue

            msg_type = msg.get("msg_type")
            content = msg.get("content", {})

            if msg_type == "stream":
                text = content.get("text", "")
                if content.get("name") == "stdout":
                    stdout_parts.append(text)
                else:
                    stderr_parts.append(text)
            elif msg_type == "error":
                tb = content.get("traceback", [])
                clean = [re.sub(r"\x1b\[[0-9;]*m", "", f) for f in tb]
                stderr_parts.append("".join(clean))
            elif msg_type in {"execute_result", "display_data"}:
                text = content.get("data", {}).get("text/plain")
                if text:
                    stdout_parts.append(text if text.endswith("\n") else f"{text}\n")
            elif msg_type == "status" and content.get("execution_state") == "idle":
                break

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)

        if stderr:
            return f"{stdout.rstrip()}\n{stderr}" if stdout else stderr
        return stdout if stdout.strip() else "[WARN] No output. Use print() to see results."

    def reset(self):
        self.execute(
            "%reset -f\nimport math\nimport numpy\nimport sympy\n"
            "import itertools\nimport collections\nimport mpmath\n"
            "mpmath.mp.dps = 64\n"
        )

    def close(self):
        try:
            self._client.stop_channels()
        except Exception:
            pass
        try:
            self._km.shutdown_kernel(now=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def scan_for_answer(text: str) -> int | None:
    pattern = r"\\boxed\s*\{\s*([0-9,]+)\s*\}"
    matches = re.findall(pattern, text)
    if matches:
        try:
            value = int(matches[-1].replace(",", ""))
            if 0 <= value <= 99999:
                return value
        except ValueError:
            pass
    return None


def extract_thinking(text: str) -> tuple[str, str]:
    start_tag, end_tag = "[THINK]", "[/THINK]"
    idx_start = text.find(start_tag)
    if idx_start == -1:
        return "", text.strip()
    idx_end = text.find(end_tag, idx_start)
    if idx_end == -1:
        return text[idx_start + len(start_tag):].strip(), ""
    thinking = text[idx_start + len(start_tag):idx_end].strip()
    remainder = (text[:idx_start] + text[idx_end + len(end_tag):]).strip()
    return thinking, remainder


def parse_tool_call(text: str) -> dict | None:
    marker = "[TOOL_CALLS]"
    args_marker = "[ARGS]"

    idx = text.find(marker)
    if idx == -1:
        return None

    reasoning = text[:idx].strip()
    after = text[idx + len(marker):]
    args_idx = after.find(args_marker)
    if args_idx == -1:
        return None

    name = after[:args_idx].strip()
    json_str = after[args_idx + len(args_marker):].strip()

    try:
        arguments = json.loads(json_str)
        return {"name": name, "arguments": arguments, "reasoning": reasoning}
    except json.JSONDecodeError:
        pass

    # Try brace-matching
    brace_start = json_str.find("{")
    if brace_start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i in range(brace_start, len(json_str)):
        c = json_str[i]
        if escape_next:
            escape_next = False
            continue
        if c == "\\":
            escape_next = True
            continue
        if c == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    arguments = json.loads(json_str[brace_start:i + 1])
                    return {"name": name, "arguments": arguments, "reasoning": reasoning}
                except json.JSONDecodeError:
                    break

    return None


def extract_code_from_text(text: str) -> str | None:
    for pat in [r"```python\s*\n(.*?)```", r"```\s*\n(.*?)```"]:
        matches = re.findall(pat, text, re.DOTALL)
        if matches:
            code = matches[-1].strip()
            if code and len(code) > 10:
                return code

    trunc_match = re.search(r"```python\s*\n(.+)", text, re.DOTALL)
    if trunc_match:
        code = trunc_match.group(1).strip()
        code = re.sub(r"`{1,3}\s*$", "", code).strip()
        if code and len(code) > 10:
            return code

    return None


# ---------------------------------------------------------------------------
# Single-problem solver that captures the full conversation
# ---------------------------------------------------------------------------

def solve_problem_for_dataset(
    client: OpenAI,
    tokenizer: PreTrainedTokenizerFast,
    sandbox: Sandbox,
    problem: str,
    seed: int = 42,
    model_name: str = "mistral-small-4",
    context_tokens: int = 50304,
    temperature: float = 0.6,
    min_p: float = 0.02,
    max_turns: int = 16,
    timeout_per_problem: float = 300.0,
) -> dict:
    """Solve a single problem, capturing the full multi-turn conversation."""

    stop_token_ids = [tokenizer.eos_token_id]
    tools = TOOL_DEFINITION

    user_input = f"{problem} {PREFERENCE_PROMPT}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    code_blocks = []
    code_outputs = []
    total_tokens = 0
    final_answer = None
    deadline = time.time() + timeout_per_problem

    for turn_idx in range(max_turns):
        if time.time() > deadline:
            break

        prompt_ids = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort="high",
        )

        max_tokens = context_tokens - len(prompt_ids)
        if max_tokens < 256:
            break

        try:
            response = client.completions.create(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt=prompt_ids,
                seed=seed,
                stream=False,
                timeout=120,
                extra_body={
                    "min_p": min_p,
                    "stop_token_ids": stop_token_ids,
                    "return_token_ids": True,
                },
            )
        except Exception as exc:
            print(f"  [T{turn_idx}] API error: {exc}")
            break

        choice = response.choices[0]
        token_ids = choice.token_ids if hasattr(choice, "token_ids") else []
        total_tokens += len(token_ids) if token_ids else (choice.usage.completion_tokens if hasattr(choice, "usage") and choice.usage else 0)

        response_text = choice.text
        if not response_text:
            break

        thinking, remainder = extract_thinking(response_text)
        tool_call = parse_tool_call(response_text)

        if tool_call and tool_call["name"].lower() == "python":
            code = tool_call["arguments"].get("code", "")
            code_blocks.append(code)

            result = sandbox.execute(code)
            code_outputs.append(result)

            is_error = result.startswith("[ERROR]") or "Traceback" in result or "Error:" in result

            reasoning_text = tool_call.get("reasoning", "")
            _, reasoning_clean = extract_thinking(reasoning_text)

            messages.append({
                "role": "assistant",
                "content": reasoning_clean[:2000] if reasoning_clean else "",
                "tool_calls": [{
                    "function": {
                        "name": tool_call["name"],
                        "arguments": json.dumps(tool_call["arguments"]),
                    }
                }],
            })
            messages.append({"role": "tool", "content": result})

            if not is_error:
                answer = scan_for_answer(result)
                if answer is not None:
                    final_answer = answer

        else:
            final_answer = scan_for_answer(remainder)
            if final_answer is None and thinking:
                final_answer = scan_for_answer(thinking)

            if final_answer is not None:
                # Add the final assistant message
                _, text_content = extract_thinking(response_text)
                messages.append({"role": "assistant", "content": text_content})
                break

            # Try extracting code from markdown blocks
            extracted_code = extract_code_from_text(remainder)
            if extracted_code:
                code_blocks.append(extracted_code)
                result = sandbox.execute(extracted_code)
                code_outputs.append(result)

                _, text_content = extract_thinking(response_text)
                messages.append({
                    "role": "assistant",
                    "content": text_content[:2000] if text_content else "",
                    "tool_calls": [{
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": extracted_code}),
                        }
                    }],
                })
                messages.append({"role": "tool", "content": result})

                answer = scan_for_answer(result)
                if answer is not None:
                    final_answer = answer
            else:
                # No tool call, no code — nudge once
                _, text_content = extract_thinking(response_text)
                messages.append({"role": "assistant", "content": text_content[:2000] if text_content else ""})
                messages.append({
                    "role": "user",
                    "content": "Use the Python tool to compute and verify, then give the final answer in \\boxed{}.",
                })

        if final_answer is not None:
            break

    # Extract full thinking trace
    full_thinking = ""
    for msg in messages:
        if msg["role"] == "assistant":
            t, _ = extract_thinking(msg.get("content", ""))
            if t:
                full_thinking += t + "\n"

    return {
        "messages": messages,
        "code_blocks": code_blocks,
        "code_outputs": code_outputs,
        "predicted_answer": final_answer,
        "thinking": full_thinking.strip(),
        "num_tool_calls": len(code_blocks),
        "total_tokens": total_tokens,
    }


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_math_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_hf_dataset(repo_id: str, split: str = "train") -> list[dict]:
    """Load from HuggingFace datasets."""
    try:
        from datasets import load_dataset
        ds = load_dataset(repo_id, split=split)
        return [dict(row) for row in ds]
    except ImportError:
        print("Install `datasets` package: pip install datasets")
        sys.exit(1)


def load_math_full_minus_500() -> list[dict]:
    """Download the 12k MATH training set (non-overlapping with MATH-500)."""
    import requests
    local_path = Path("math_full_minus_math500.json")

    if local_path.exists():
        return load_math_json(str(local_path))

    url = (
        "https://raw.githubusercontent.com/rasbt/math_full_minus_math500/"
        "refs/heads/main/math_full_minus_math500.json"
    )
    print(f"Downloading MATH training set from {url}...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.json()

    with local_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"Downloaded {len(data)} problems to {local_path}")
    return data


# ---------------------------------------------------------------------------
# Incremental JSON writer (crash-safe, matching Rasbt's pattern)
# ---------------------------------------------------------------------------

def write_rows_json(rows: list[dict], out_file: Path):
    tmp = out_file.with_name(f"{out_file.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(out_file)


def load_resume_rows(out_file: Path) -> list[dict]:
    with out_file.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate code-augmented math distillation dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base_url", type=str, default="http://0.0.0.0:8000/v1",
                        help="vLLM server base URL")
    parser.add_argument("--model_name", type=str, default="mistral-small-4",
                        help="Served model name")
    parser.add_argument("--model_path", type=str,
                        default="/kaggle/input/datasets/johnnyhyland/mistral-small-4-119b-nvfp4",
                        help="Path to tokenizer (for chat template)")
    parser.add_argument("--math_json", type=str, default=None,
                        help="Path to JSON file with math problems")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HuggingFace dataset repo ID (e.g., rasbt/math_full_minus_math500)")
    parser.add_argument("--download_math12k", action="store_true",
                        help="Download the 12k MATH training set")
    parser.add_argument("--dataset_size", type=int, default=500,
                        help="Number of problems to process")
    parser.add_argument("--out_file", type=str, default="code_distill_data.json",
                        help="Output JSON file path")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing output file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Sampling temperature")
    parser.add_argument("--min_p", type=float, default=0.02, help="Min-p sampling")
    parser.add_argument("--context_tokens", type=int, default=50304,
                        help="Max context window")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="Timeout per problem in seconds")
    parser.add_argument("--max_turns", type=int, default=16,
                        help="Max conversation turns per problem")
    parser.add_argument("--verbose", action="store_true", help="Print progress details")

    args = parser.parse_args()

    # --- Load problems ---
    if args.math_json:
        math_data = load_math_json(args.math_json)
    elif args.hf_dataset:
        math_data = load_hf_dataset(args.hf_dataset)
    elif args.download_math12k:
        math_data = load_math_full_minus_500()
    else:
        print("ERROR: Specify --math_json, --hf_dataset, or --download_math12k")
        sys.exit(1)

    selected = math_data[:args.dataset_size]
    num_problems = len(selected)
    print(f"Loaded {num_problems} problems")

    # --- Load tokenizer ---
    print(f"Loading tokenizer from {args.model_path}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model_path, extra_special_tokens={})

    # --- Connect to vLLM server ---
    client = OpenAI(base_url=args.base_url, api_key="sk-local", timeout=120)
    try:
        client.models.list()
        print("Connected to vLLM server")
    except Exception as exc:
        print(f"Cannot connect to vLLM at {args.base_url}: {exc}")
        print("Start the vLLM server first (e.g., from the competition notebook)")
        sys.exit(1)

    # --- Start sandbox ---
    print("Starting Jupyter sandbox...")
    sandbox = Sandbox(timeout=30)

    # --- Resume handling ---
    out_file = Path(args.out_file).resolve()
    rows = []
    start_idx = 0

    if args.resume and out_file.exists():
        rows = load_resume_rows(out_file)
        start_idx = len(rows)
        print(f"Resuming from row {start_idx}/{num_problems}")
    else:
        write_rows_json(rows, out_file)

    if start_idx >= num_problems:
        print("All problems already completed.")
        return

    # --- Generation loop ---
    remaining = selected[start_idx:]
    start_time = time.time()
    correct_count = 0
    total_processed = 0

    print(f"\nGenerating dataset: {len(remaining)} problems remaining\n")

    for offset, problem_data in enumerate(remaining):
        idx = start_idx + offset + 1
        problem_text = problem_data.get("problem", "")

        # Handle different answer field names
        gtruth = problem_data.get("answer", problem_data.get("gtruth_answer", ""))

        if not problem_text:
            print(f"[{idx}/{num_problems}] SKIP: empty problem")
            continue

        print(f"[{idx}/{num_problems}] Solving...", end=" ", flush=True)

        sandbox.reset()

        try:
            result = solve_problem_for_dataset(
                client=client,
                tokenizer=tokenizer,
                sandbox=sandbox,
                problem=problem_text,
                seed=args.seed + offset,
                model_name=args.model_name,
                context_tokens=args.context_tokens,
                temperature=args.temperature,
                min_p=args.min_p,
                max_turns=args.max_turns,
                timeout_per_problem=args.timeout,
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            continue

        # Check correctness
        predicted = result["predicted_answer"]
        try:
            correct = predicted is not None and int(predicted) == int(gtruth)
        except (ValueError, TypeError):
            correct = False

        if correct:
            correct_count += 1

        total_processed += 1

        row = {
            "problem": problem_text,
            "gtruth_answer": str(gtruth),
            "messages": result["messages"],
            "code_blocks": result["code_blocks"],
            "code_outputs": result["code_outputs"],
            "predicted_answer": predicted,
            "correct": correct,
            "thinking": result["thinking"],
            "num_tool_calls": result["num_tool_calls"],
            "total_tokens": result["total_tokens"],
        }

        rows.append(row)
        write_rows_json(rows, out_file)

        status = "CORRECT" if correct else f"WRONG (pred={predicted}, gt={gtruth})"
        elapsed = time.time() - start_time
        rate = total_processed / elapsed if elapsed > 0 else 0
        eta = (len(remaining) - offset - 1) / rate if rate > 0 else 0

        print(f"{status} | tools={result['num_tool_calls']} | "
              f"acc={correct_count}/{total_processed} ({100*correct_count/max(total_processed,1):.1f}%) | "
              f"ETA: {eta/60:.0f}min")

        if args.verbose:
            for i, (code, output) in enumerate(zip(result["code_blocks"], result["code_outputs"])):
                print(f"  Code {i+1}: {code[:100]}...")
                print(f"  Output: {output[:200]}...")

    # --- Summary ---
    elapsed = time.time() - start_time
    total_correct = sum(1 for r in rows if r["correct"])
    total_with_code = sum(1 for r in rows if r["num_tool_calls"] > 0)

    print(f"\n{'='*60}")
    print(f"DATASET GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total examples:       {len(rows)}")
    print(f"Correct answers:      {total_correct} ({100*total_correct/max(len(rows),1):.1f}%)")
    print(f"With code execution:  {total_with_code} ({100*total_with_code/max(len(rows),1):.1f}%)")
    print(f"Avg tool calls:       {sum(r['num_tool_calls'] for r in rows)/max(len(rows),1):.1f}")
    print(f"Total time:           {elapsed/60:.1f} min")
    print(f"Output:               {out_file}")

    # Write filtered version (correct + has code only)
    filtered = [r for r in rows if r["correct"] and r["num_tool_calls"] > 0]
    filtered_path = out_file.with_name(f"{out_file.stem}_filtered{out_file.suffix}")
    write_rows_json(filtered, filtered_path)
    print(f"Filtered (correct+code): {len(filtered)} examples -> {filtered_path}")

    sandbox.close()


if __name__ == "__main__":
    main()
