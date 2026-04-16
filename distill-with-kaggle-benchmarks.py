"""
Kaggle Benchmark Task: Generate Code-Augmented Math Distillation Data
=====================================================================

Upload this as a Kaggle Benchmark task notebook to use your $100/month
AI quota for generating distillation traces from strong models
(Gemini 2.5 Flash/Pro, etc.) with code execution.

The traces are saved as JSON in /kaggle/working/ and can be downloaded
to finetune Mistral Small 4 for AIMO-3.

Setup:
  1. Go to https://www.kaggle.com/benchmarks/tasks/new
  2. Paste this code into the notebook cells
  3. Run with your chosen model (e.g. google/gemini-2.5-flash)
  4. Download the output traces from the notebook output

The task uses kbench's built-in Python script runner for code execution,
so the model can write+run code to solve math problems.
"""

# %% Cell 1: Setup
import os
os.environ["RENDER_SUBRUNS"] = "False"  # Speed up large evaluations

import concurrent.futures
import glob
import json
import logging
import multiprocessing as mp
import re
import time
import kaggle_benchmarks as kbench
import pandas as pd

# List available models — pick the strongest for distillation
print("Available models:")
for name in sorted(kbench.llms.keys()):
    print(f"  {name}")

# %% Cell 2: Math problem dataset
# Load problems explicitly from a Kaggle input file or HuggingFace.
# There is intentionally no inline fallback.

# Set this to an actual Kaggle input JSON only if you have one.
# Otherwise the notebook will use Hugging Face below.
DATASET_JSON_PATH = None
HF_DATASET_NAME = "rasbt/math_full_minus_math500"
HF_DATASET_SPLIT = "train"
USE_HF_DATASET = True


def load_problem_rows_from_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return [dict(row) for row in rows]


def normalize_problem_rows(rows: list[dict]) -> list[dict]:
    normalized = []
    for row in rows:
        problem = row.get("problem")
        answer = row.get("answer", row.get("gtruth_answer", ""))
        if not problem:
            continue

        clean = str(answer).strip().replace(",", "")
        if clean.isdigit() and 0 <= int(clean) <= 99999:
            normalized.append({"problem": problem, "answer": clean})

    return normalized


MATH_PROBLEMS = []
DATA_SOURCE = None

if DATASET_JSON_PATH and os.path.exists(DATASET_JSON_PATH):
    DATA_SOURCE = f"json:{DATASET_JSON_PATH}"
    MATH_PROBLEMS = normalize_problem_rows(load_problem_rows_from_json(DATASET_JSON_PATH))
elif USE_HF_DATASET:
    from datasets import load_dataset

    DATA_SOURCE = f"hf:{HF_DATASET_NAME}:{HF_DATASET_SPLIT}"
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT)
    MATH_PROBLEMS = normalize_problem_rows([dict(row) for row in ds if row.get("level") == "Level 5"])
else:
    raise RuntimeError(
        "No dataset source found. Set DATASET_JSON_PATH to an existing Kaggle input file "
        "or enable USE_HF_DATASET."
    )

problems_df = pd.DataFrame(MATH_PROBLEMS).drop_duplicates(subset=["problem"]).reset_index(drop=True)
print(f"\nLoaded {len(problems_df)} problems from {DATA_SOURCE}")
print(problems_df.head())

# %% Cell 3: Distillation task definition

SYSTEM_INSTRUCTION = (
    "You are a world-class International Mathematical Olympiad (IMO) competitor.\n"
    "The final answer must be a non-negative integer between 0 and 99999.\n"
    "Always write Python code to verify your mathematical reasoning before answering.\n"
    "You must place the final integer answer inside \\boxed{}.\n\n"
    "Approach:\n"
    "1. Analyze the problem carefully\n"
    "2. Write Python code to compute/verify\n"
    "3. Check the result\n"
    "4. Give final answer in \\boxed{}"
)

COLLECTED_TRACES = []

# Conservative defaults for notebook runs.
N_JOBS = 1
ROW_TIMEOUT_SECONDS = 900
MAX_TURNS = 6
CODE_TIMEOUT_SECONDS = 45
PROBLEM_TIMEOUT_SECONDS = 180
LLM_CALL_TIMEOUT_SECONDS = 120  # Wall-clock cap per llm.prompt() call
MAX_NEW_PROBLEMS_PER_RUN = 300

RESUME_GLOB_PATTERNS = [
    "/kaggle/input/**/distill_traces.json",
    "/kaggle/input/**/distill_traces_partial.json",
    "/kaggle/input/**/distill_traces_filtered.json",
]


def find_resume_trace_file() -> str | None:
    """Find a previously exported trace file added back as a Kaggle input."""
    candidates = []

    for pattern in RESUME_GLOB_PATTERNS:
        candidates.extend(glob.glob(pattern, recursive=True))

    if not candidates:
        return None

    candidates = sorted(set(candidates))
    preferred_suffixes = [
        "distill_traces.json",
        "distill_traces_partial.json",
        "distill_traces_filtered.json",
    ]

    for suffix in preferred_suffixes:
        for path in candidates:
            if path.endswith(suffix):
                return path

    return candidates[0]


def load_existing_traces() -> list[dict]:
    """Load prior traces if the notebook was resumed with an input dataset."""
    resume_path = find_resume_trace_file()
    if resume_path is None:
        print("No prior trace input found. Starting a fresh run.")
        return []

    try:
        with open(resume_path, "r", encoding="utf-8") as f:
            traces = json.load(f)
        print(f"Loaded {len(traces)} prior traces from {resume_path}")
        return traces
    except Exception as exc:
        print(f"Failed to load prior traces from {resume_path}: {exc}")
        return []


def dedupe_traces_by_problem(traces: list[dict]) -> list[dict]:
    """Keep the latest trace for each problem string."""
    deduped = {}
    for trace in traces:
        problem = trace.get("problem")
        if problem:
            deduped[problem] = trace
    return list(deduped.values())


def scan_for_answer(text: str) -> int | None:
    """Extract \\boxed{N} answer from text."""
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


def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced Python code blocks from a model response."""
    patterns = [r"```python\s*\n(.*?)```", r"```\s*\n(.*?)```"]
    blocks = []

    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            code = match.strip()
            if code and len(code) > 10 and code not in blocks:
                blocks.append(code)

    return blocks


def _run_code_in_subprocess(code: str, result_queue):
    """Run kbench's Python runner in a child process so it can be terminated safely."""
    try:
        result = kbench.tools.python.script_runner.run_code(code)
        result_queue.put({
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "error": None,
        })
    except Exception as exc:
        result_queue.put({
            "stdout": "",
            "stderr": "",
            "error": f"{type(exc).__name__}: {exc}",
        })


def execute_code_with_timeout(code: str, timeout_seconds: int = CODE_TIMEOUT_SECONDS) -> str:
    """Execute generated code with a real wall-clock timeout."""
    ctx = mp.get_context("fork")
    result_queue = ctx.Queue()
    process = ctx.Process(target=_run_code_in_subprocess, args=(code, result_queue))
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(5)
        return f"[ERROR] Code execution timed out after {timeout_seconds} seconds"

    if result_queue.empty():
        return "[ERROR] Code execution failed without returning output"

    payload = result_queue.get()
    if payload.get("error"):
        return f"[ERROR] {payload['error']}"

    stdout = payload.get("stdout", "")
    stderr = payload.get("stderr", "")
    if stderr:
        return f"{stdout}\n[STDERR]: {stderr}" if stdout else f"[STDERR]: {stderr}"
    return stdout


def _llm_prompt_with_timeout(llm, prompt: str, timeout: int = LLM_CALL_TIMEOUT_SECONDS) -> str:
    """Call llm.prompt() with a real wall-clock timeout using a thread."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(llm.prompt, prompt)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"llm.prompt() did not return within {timeout}s")


@kbench.task(store_task=False)
def solve_math_problem(llm, problem: str, answer: str) -> bool:
    """
    Multi-turn math solving with code execution.
    Returns True if the model's answer matches ground truth.
    Saves the full conversation trace as a side effect.
    """
    max_turns = MAX_TURNS
    messages_trace = []
    code_blocks = []
    code_outputs = []
    predicted_answer = None
    start_time = time.time()
    problem_preview = problem.replace("\n", " ")[:100]
    print(f"Starting problem: {problem_preview}...")

    # Initial prompt
    user_prompt = (
        f"{problem}\n\n"
        "Write Python code using math, numpy, or sympy to solve and verify this problem. "
        "Show your reasoning, then give the final integer answer in \\boxed{}."
    )

    try:
      with kbench.chats.new(f"solve_{hash(problem) % 10000}"):
        # Set system context
        kbench.user.send(f"[System] {SYSTEM_INSTRUCTION}")
        first_response = _llm_prompt_with_timeout(llm, user_prompt)

        messages_trace.append({"role": "user", "content": user_prompt})
        messages_trace.append({"role": "assistant", "content": first_response})

        # Extract and run any code already present in the first response.
        first_blocks = extract_python_blocks(first_response)
        for code in first_blocks:
            code_blocks.append(code)
            output = execute_code_with_timeout(code)
            code_outputs.append(output)

        # Check if answer already present
        predicted_answer = scan_for_answer(first_response)
        if predicted_answer is None:
            for output in code_outputs:
                predicted_answer = scan_for_answer(output)
                if predicted_answer is not None:
                    break

        # Multi-turn: extract code, execute, feed back
        current_response = first_response
        for turn in range(max_turns):
            if time.time() - start_time > PROBLEM_TIMEOUT_SECONDS:
                print(f"Problem timeout after {PROBLEM_TIMEOUT_SECONDS}s; moving on.")
                break
            if predicted_answer is not None:
                break

            # Try to extract code from the response
            code = kbench.tools.python.extract_code(current_response)
            if code:
                code_blocks.append(code)
                output = execute_code_with_timeout(code)
                code_outputs.append(output)

                # Check if code output contains the answer
                predicted_answer = scan_for_answer(output)

                # Feed result back and ask to continue
                feedback = f"Code output:\n```\n{output}\n```\n"
                if predicted_answer is None:
                    feedback += "Based on this output, continue solving. Give the final answer in \\boxed{}."
                else:
                    feedback += "Confirm the final answer in \\boxed{}."

                messages_trace.append({"role": "user", "content": feedback})
                current_response = _llm_prompt_with_timeout(llm, feedback)
                messages_trace.append({"role": "assistant", "content": current_response})

                # Check the new response for answer
                new_answer = scan_for_answer(current_response)
                if new_answer is not None:
                    predicted_answer = new_answer
            else:
                # No code found — ask model to write code
                nudge = "Please write Python code to solve this problem, then give the answer in \\boxed{}."
                messages_trace.append({"role": "user", "content": nudge})
                current_response = _llm_prompt_with_timeout(llm, nudge)
                messages_trace.append({"role": "assistant", "content": current_response})
                predicted_answer = scan_for_answer(current_response)
    except Exception as exc:
        logging.warning(f"Problem failed ({type(exc).__name__}): {problem_preview}... — skipping.")
        predicted_answer = None

    elapsed = time.time() - start_time
    expected = int(answer)
    correct = (predicted_answer == expected) if predicted_answer is not None else False

    # Store the full trace
    trace = {
        "problem": problem,
        "gtruth_answer": answer,
        "predicted_answer": predicted_answer,
        "correct": correct,
        "messages": messages_trace,
        "code_blocks": code_blocks,
        "code_outputs": code_outputs,
        "num_tool_calls": len(code_blocks),
        "elapsed_seconds": round(elapsed, 1),
        "model": llm.name if hasattr(llm, "name") else "unknown",
    }
    COLLECTED_TRACES.append(trace)

    # Incremental save every 10 problems
    if len(COLLECTED_TRACES) % 10 == 0:
        _save_traces(COLLECTED_TRACES, "/kaggle/working/distill_traces_partial.json")

    return correct


def _save_traces(traces: list, path: str):
    """Save traces to JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(traces)} traces to {path}")


# %% Cell 4: Main evaluation task

@kbench.task()
def math_distillation_benchmark(llm, df: pd.DataFrame) -> tuple[float, float]:
    """
    Run distillation over the full dataset.
    Returns (accuracy, std) for the leaderboard.
    """
    global COLLECTED_TRACES
    COLLECTED_TRACES = dedupe_traces_by_problem(load_existing_traces())

    completed_problems = {trace["problem"] for trace in COLLECTED_TRACES if trace.get("problem") and trace.get("correct")}
    pending_df = df[~df["problem"].isin(completed_problems)].reset_index(drop=True)
    if MAX_NEW_PROBLEMS_PER_RUN is not None:
        pending_df = pending_df.head(MAX_NEW_PROBLEMS_PER_RUN).reset_index(drop=True)

    print(f"Existing traces: {len(COLLECTED_TRACES)}")
    print(f"Pending problems: {len(pending_df)}")
    print(f"Batch cap: {MAX_NEW_PROBLEMS_PER_RUN}")

    if pending_df.empty:
        print("Nothing new to run. Reusing existing traces only.")
    else:
        print(
            f"Running with n_jobs={N_JOBS}, row_timeout={ROW_TIMEOUT_SECONDS}s, "
            f"problem_timeout={PROBLEM_TIMEOUT_SECONDS}s, code_timeout={CODE_TIMEOUT_SECONDS}s, "
            f"max_turns={MAX_TURNS}"
        )
        try:
            with kbench.client.enable_cache():
                solve_math_problem.evaluate(
                    llm=[llm],
                    evaluation_data=pending_df,
                    n_jobs=N_JOBS,
                    timeout=ROW_TIMEOUT_SECONDS,
                    max_attempts=1,
                    remove_run_files=True,
                )
        except TimeoutError:
            print("Evaluation hit the kbench row timeout. Keeping partial traces collected so far.")
            _save_traces(COLLECTED_TRACES, "/kaggle/working/distill_traces_partial.json")
        except Exception as exc:
            print(f"Evaluation stopped early: {type(exc).__name__}: {exc}")
            print("Keeping partial traces collected so far.")
            _save_traces(COLLECTED_TRACES, "/kaggle/working/distill_traces_partial.json")

    COLLECTED_TRACES = dedupe_traces_by_problem(COLLECTED_TRACES)

    correctness = [int(bool(t.get("correct", False))) for t in COLLECTED_TRACES]
    accuracy = float(pd.Series(correctness).mean()) if correctness else 0.0
    std = float(pd.Series(correctness).std()) if len(correctness) > 1 else 0.0

    # Final save
    _save_traces(COLLECTED_TRACES, "/kaggle/working/distill_traces.json")

    # Also save filtered (correct + has code) version
    filtered = [t for t in COLLECTED_TRACES if t["correct"] and t["num_tool_calls"] > 0]
    _save_traces(filtered, "/kaggle/working/distill_traces_filtered.json")

    print(f"\n{'='*60}")
    print(f"DISTILLATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total problems:    {len(COLLECTED_TRACES)}")
    print(f"Correct:           {sum(1 for t in COLLECTED_TRACES if t['correct'])}")
    print(f"With code:         {sum(1 for t in COLLECTED_TRACES if t['num_tool_calls'] > 0)}")
    print(f"Filtered (usable): {len(filtered)}")
    print(f"Accuracy:          {accuracy:.3f} ± {std:.3f}")
    print(f"{'='*60}")

    return accuracy, std


# %% Cell 5: Pick distillation model
# Sonnet is usually the better throughput/cost choice for bulk trace generation.
# Switch to Opus if you want fewer, higher-quality traces.
TEACHER_MODEL_NAME = "anthropic/claude-sonnet-4-6@default"
TEACHER_MODEL = kbench.llms[TEACHER_MODEL_NAME]
print(f"Teacher model: {TEACHER_MODEL.name}")

# %% Cell 6: Run the benchmark
run = math_distillation_benchmark.run(TEACHER_MODEL, problems_df)
run

# %% Cell 7: Choose this task for the leaderboard
# %choose math_distillation_benchmark
