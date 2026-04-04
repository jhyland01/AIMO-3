"""Utilities for converting AIMO distillation traces into GPT-OSS Harmony conversations."""

from __future__ import annotations

import re
from typing import Iterable


SYSTEM_PROMPT = (
    "You are a world-class International Mathematical Olympiad (IMO) competitor. "
    "The final answer must be a non-negative integer between 0 and 99999. "
    "You must place the final integer answer inside \\boxed{}."
)

TOOL_PROMPT = (
    "Use this tool to execute Python code. The environment is a stateful "
    "Jupyter notebook. You must use print() to output results."
)

PREFERENCE_PROMPT = "You have access to `math`, `numpy` and `sympy` to solve the problem."

VALID_CHANNELS = ["analysis", "commentary", "final"]

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\s*\{\s*[^}]+\s*\}")
FINAL_ANSWER_RE = re.compile(r"final\s+answer", re.IGNORECASE)


def build_initial_user_prompt(problem: str) -> str:
    return f"{problem} {PREFERENCE_PROMPT}"


def make_system_message() -> dict:
    return {
        "role": "system",
        "content": [
            {
                "type": "system_content",
                "model_identity": SYSTEM_PROMPT,
                "reasoning_effort": "High",
                "channel_config": {
                    "valid_channels": VALID_CHANNELS,
                    "channel_required": True,
                },
                "tools": {
                    "python": {
                        "name": "python",
                        "description": TOOL_PROMPT,
                        "tools": [],
                    }
                },
            }
        ],
    }


def make_text_message(
    role: str,
    text: str,
    *,
    channel: str | None = None,
    recipient: str | None = None,
    content_type: str | None = None,
    name: str | None = None,
) -> dict:
    message = {"role": role, "content": text}
    if name is not None:
        message["name"] = name
    if channel is not None:
        message["channel"] = channel
    if recipient is not None:
        message["recipient"] = recipient
    if content_type is not None:
        message["content_type"] = content_type
    return message


def is_harmony_message_list(messages: object) -> bool:
    if not isinstance(messages, list) or not messages:
        return False
    first = messages[0]
    if not isinstance(first, dict):
        return False
    content = first.get("content")
    if isinstance(content, list) and content:
        first_content = content[0]
        return isinstance(first_content, dict) and "type" in first_content
    return any(key in first for key in ("channel", "recipient", "content_type", "name"))


def extract_code_blocks(text: str) -> list[str]:
    return [match.strip("\n") for match in CODE_BLOCK_RE.findall(text) if match.strip()]


def split_assistant_segments(text: str) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []
    cursor = 0
    for match in CODE_BLOCK_RE.finditer(text):
        prefix = text[cursor:match.start()].strip()
        if prefix:
            segments.append(("text", prefix))
        code = match.group(1).strip("\n")
        if code.strip():
            segments.append(("code", code))
        cursor = match.end()

    suffix = text[cursor:].strip()
    if suffix:
        segments.append(("text", suffix))
    return segments


def text_has_final_answer(text: str) -> bool:
    return bool(BOXED_RE.search(text) or FINAL_ANSWER_RE.search(text))


def is_initial_trace_prompt(content: str, problem: str) -> bool:
    content = content.strip()
    return problem in content and "Write Python code" in content


def should_skip_user_message(content: str, problem: str) -> bool:
    stripped = content.strip()
    if not stripped:
        return True
    if stripped.startswith("[System]"):
        return True
    if is_initial_trace_prompt(stripped, problem):
        return True
    if stripped.startswith("Code output:"):
        return True
    return False


def _append_assistant_segments(messages: list[dict], text: str, code_outputs: Iterable[str]) -> int:
    used_outputs = 0
    output_iter = iter(code_outputs)
    segments = split_assistant_segments(text)

    if not segments and text.strip():
        channel = "final" if text_has_final_answer(text) else "analysis"
        messages.append(make_text_message("assistant", text.strip(), channel=channel))
        return used_outputs

    for kind, segment in segments:
        if kind == "text":
            channel = "final" if text_has_final_answer(segment) else "analysis"
            messages.append(make_text_message("assistant", segment, channel=channel))
            continue

        messages.append(
            make_text_message(
                "assistant",
                segment,
                channel="commentary",
                recipient="python",
                content_type="code",
            )
        )
        try:
            output = next(output_iter)
        except StopIteration:
            continue
        messages.append(
            make_text_message(
                "tool",
                output,
                name="python",
                channel="commentary",
                recipient="assistant",
            )
        )
        used_outputs += 1

    return used_outputs


def convert_raw_trace_to_harmony(example: dict) -> dict | None:
    problem = example.get("problem")
    if not problem:
        return None

    src_messages = example.get("messages") or []
    code_outputs = list(example.get("code_outputs") or [])
    predicted_answer = example.get("predicted_answer")

    messages = [
        make_system_message(),
        make_text_message("user", build_initial_user_prompt(problem)),
    ]

    output_cursor = 0

    for message in src_messages:
        role = message.get("role")
        content = (message.get("content") or "").strip()

        if role == "user":
            if should_skip_user_message(content, problem):
                continue
            messages.append(make_text_message("user", content))
            continue

        if role != "assistant" or not content:
            continue

        used_outputs = _append_assistant_segments(messages, content, code_outputs[output_cursor:])
        output_cursor += used_outputs

    if not any(msg.get("role") == "assistant" and text_has_final_answer(str(msg.get("content", ""))) for msg in messages):
        if predicted_answer is not None:
            messages.append(
                make_text_message(
                    "assistant",
                    f"The final answer is \\boxed{{{predicted_answer}}}.",
                    channel="final",
                )
            )

    if not any(msg.get("role") == "assistant" for msg in messages):
        return None

    return {
        "problem": problem,
        "gtruth_answer": example.get("gtruth_answer"),
        "predicted_answer": predicted_answer,
        "correct": example.get("correct", False),
        "num_tool_calls": example.get("num_tool_calls", 0),
        "model": example.get("model") or example.get("source_model") or "unknown",
        "messages": messages,
    }