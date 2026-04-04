import argparse
import json
import re
from pathlib import Path


def extract_python_blocks(text: str) -> list[str]:
    patterns = [r"```python\s*\n(.*?)```", r"```\s*\n(.*?)```"]
    blocks = []

    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            code = match.strip()
            if code and len(code) > 10 and code not in blocks:
                blocks.append(code)

    return blocks


def recover_trace(trace: dict) -> dict:
    if trace.get("code_blocks"):
        trace["num_tool_calls"] = len(trace["code_blocks"])
        return trace

    recovered_blocks = []
    for msg in trace.get("messages", []):
        if msg.get("role") == "assistant":
            for block in extract_python_blocks(msg.get("content", "")):
                if block not in recovered_blocks:
                    recovered_blocks.append(block)

    trace["code_blocks"] = recovered_blocks
    if not trace.get("code_outputs"):
        trace["code_outputs"] = []
    trace["num_tool_calls"] = len(recovered_blocks)
    return trace


def main():
    parser = argparse.ArgumentParser(description="Recover code blocks embedded in assistant messages")
    parser.add_argument("input", help="Input trace JSON")
    parser.add_argument("--output", help="Output path; defaults to *_recovered.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_recovered{input_path.suffix}")

    with input_path.open("r", encoding="utf-8") as f:
        traces = json.load(f)

    recovered = [recover_trace(trace) for trace in traces]

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(recovered, f, indent=2, ensure_ascii=False)

    with_code = sum(1 for trace in recovered if trace.get("num_tool_calls", 0) > 0)
    print(f"Recovered file written to: {output_path}")
    print(f"Traces: {len(recovered)}")
    print(f"Traces with code blocks: {with_code}")


if __name__ == "__main__":
    main()
