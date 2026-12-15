# AI Mathematical Olympiad Progress Prize 3 (AIMO-3)

End-to-end distillation, QLoRA fine-tuning, streaming shard merging, and Tool-Integrated Reasoning (TIR) inference pipeline for the [Kaggle AI Mathematical Olympiad Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) — solving olympiad-level mathematics problems (national olympiad to IMO difficulty) with **GPT-OSS 120B** on a single **NVIDIA H100 80GB** GPU within a 5-hour runtime budget.

---

## Competition Overview

- **Task:** Solve 110 original, contamination-free LaTeX mathematics problems across algebra, combinatorics, geometry, and number theory (10 reference, 50 public test, 50 private test).
- **Answer space:** Non-negative integers in `0–99999` (no implicit modulo).
- **Evaluation:** Penalised accuracy across two independent reruns on the private test set (`1.0` if both runs match, `0.5` if one matches, `0.0` if neither matches).
- **Constraints:** Offline Kaggle notebook (`<= 5 hours` GPU runtime on a single H100 80GB, served sequentially through the Kaggle evaluation API).

---

## Tool-Integrated Reasoning & Weighted Entropy Voting

Our inference notebook (`43-50-aimo-3-gpt-oss-120b-weighted-entropy.ipynb`) serves a QLoRA-merged **GPT-OSS 120B** MoE checkpoint (`117B` total / `5.1B` active parameters) through a local **vLLM** OpenAI-compatible server with FP8 KV caching (`kv_cache_dtype = "fp8_e4m3"`), prefix caching, async scheduling, and a `65,536`-token context window:

![AIMO-3 Tool-Integrated Reasoning and Weighted Entropy Voting Pipeline](docs/diagrams/tir_inference_pipeline.svg)

Key inference components:

- **Adaptive Per-Problem Time Budgeting:** Reserves `270s` base time per remaining problem within the `17,400s` total notebook budget, allowing difficult problems to draw up to `900s` from accumulated slack.
- **8 Parallel Multi-Turn TIR Workers:** Uses a `ThreadPoolExecutor` backed by a pool of **16 persistent Jupyter kernels** preloaded with `math`, `numpy`, `sympy`, `mpmath`, and `itertools`. Up to **128 turns** per attempt parse OpenAI Harmony channels (`analysis`, `python`, `final`), wrap bare final expressions in `print()`, execute code with a `6s` timeout, and stream outputs back into context.
- **Early-Stopping Gate (`4 / 8` Consensus):** Immediately signals a shared `threading.Event` and cancels remaining workers once four attempts agree on an identical valid integer in `[0, 99999]`.
- **Composite Inverse-Entropy Voting (`1 / H_eff`):** Computes token-level Shannon entropy from streamed `top_logprobs = 5` and combines five signals into an effective entropy score:
  `H_eff = 0.3·mean + 0.4·pos_decay(0.995) + 0.2·std + 0.9·high_H_ratio(>2.0 bits) − 0.1·low_H_streak(<0.5 bits)`.
  Each valid candidate answer accumulates weight `1 / H_eff`, prioritising steady, low-entropy reasoning chains near the final answer over simple unweighted majority vote.

---

## Distillation, Harmony QLoRA & Streaming Shard Merge

Training and deploying a 120B-parameter MoE within Kaggle's single-GPU VRAM and disk constraints requires an end-to-end three-stage workflow:

![AIMO-3 Knowledge Distillation, Harmony QLoRA, and Streaming Shard Merge Workflow](docs/diagrams/qlora_distillation_workflow.svg)

1. **Code-Augmented Teacher Distillation (`distill-with-kaggle-benchmarks.py`):** Uses `kaggle_benchmarks` (`kbench`) with frontier teacher LLMs and Python execution on Level-5 MATH problems (`rasbt/math_full_minus_math500`, filtered to integer answers in `0–99999`, up to 6 code turns) to export resumable JSON reasoning traces (`distill_traces.json`).
2. **Filtering, Verification & Harmony QLoRA SFT (`aimo3-finetune-gpt-oss(2).ipynb`):** Filters for correct traces containing `1–20` tool calls, supports optional subprocess code verification (`60s` timeout), formats conversations into OpenAI's `HARMONY_GPT_OSS` schema, and fine-tunes `unsloth/gpt-oss-120b-unsloth-bnb-4bit` via Unsloth QLoRA (`r = 16`, `α = 16`, `dropout = 0.0`, targeting `q/k/v/o_proj` and `gate/up/down_proj`, `max_seq_len = 8192`, fitting in ~65 GB VRAM on an H100).
3. **Constant-RAM Streaming CPU Shard Merge (`merge_lora.py`):** Because merging a full 120B checkpoint on disk exceeds Kaggle's working-directory quota, `merge_lora.py` loads one base safetensors shard at a time on CPU (~5–10 GB peak RAM), applies `W_merged = W_base + (α / r) · B @ A`, uploads each merged shard directly to HuggingFace Hub, and deletes the temporary local file before importing the merged model back into Kaggle for vLLM serving.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `43-50-aimo-3-gpt-oss-120b-weighted-entropy.ipynb` | Kaggle H100 inference notebook implementing vLLM serving (`fp8_e4m3` KV cache + prefix caching), persistent Jupyter kernel pool, multi-turn Harmony TIR, adaptive time budgeting, `4/8` early stopping, and composite `1 / H_eff` weighted voting |
| `distill-with-kaggle-benchmarks.py` | Kaggle Benchmarks task script generating code-augmented mathematical distillation traces with resumable JSON export |
| `aimo3-finetune-gpt-oss(1).ipynb` | Initial QLoRA fine-tuning notebook for GPT-OSS 120B |
| `aimo3-finetune-gpt-oss(2).ipynb` | Updated Unsloth 4-bit QLoRA fine-tuning notebook with Harmony formatting, optional subprocess code verification, and validation evaluation |
| `merge_lora.py` | Streaming shard-by-shard CPU LoRA merge script uploading directly to HuggingFace Hub without hitting Kaggle disk limits |
| `nb_edit.py` | Utility script for programmatic notebook editing |
| `Notes.md` | Competition rules, analysis of NemoSkills' AIMO-2 winning solution and Nemotron 3 Nano, gap analysis, and single-H100 vs multi-GPU improvement roadmap |
| `docs/generate_diagrams.py` | Zero-dependency Python script regenerating all SVG architecture diagrams |
| `docs/diagrams/*.svg` | Vector TIR inference and QLoRA distillation workflow diagrams |

---

## Regenerating the Diagrams

`docs/generate_diagrams.py` uses only the Python standard library:

```bash
python3 docs/generate_diagrams.py
```
