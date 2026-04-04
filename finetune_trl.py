"""TRL SFT finetuning for GPT-OSS on Harmony-formatted math/tool traces.

This script expects dependencies and model weights to be provisioned by the
runtime environment, for example on Kaggle. It does not install packages or
prepare the environment itself.

Supported modes:
    - LoRA (default)
    - QLoRA (4-bit base model + LoRA)
    - Full finetuning

Input data can be either:
    - raw traces from distill-with-kaggle-benchmarks.py
    - converted Harmony conversations from convert_traces_to_gptoss.py
"""

import argparse
import json
import random

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from gptoss_harmony_data import convert_raw_trace_to_harmony, is_harmony_message_list

try:
    from openai_harmony import (
        Conversation,
        HarmonyEncodingName,
        Message,
        RenderConversationConfig,
        Role,
        load_harmony_encoding,
    )
except ImportError as exc:  # pragma: no cover - runtime dependency on Kaggle
    raise ImportError(
        "openai_harmony is required at runtime for GPT-OSS finetuning. "
        "Provision it in the Kaggle environment before running this script."
    ) from exc


DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

COMMON_LORA_SUFFIXES = DEFAULT_LORA_TARGETS + [
    "qkv_proj",
    "out_proj",
    "fc1",
    "fc2",
    "wq",
    "wk",
    "wv",
    "wo",
]


def load_distillation_data(
    data_path: str,
    *,
    only_correct: bool,
    min_tool_calls: int,
) -> list[dict]:
    """Load either raw traces or already-converted Harmony examples."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    filtered = []
    for example in data:
        if only_correct and not example.get("correct", False):
            continue
        if example.get("num_tool_calls", 0) < min_tool_calls:
            continue
        filtered.append(example)

    print(
        f"Loaded {len(data)} examples, {len(filtered)} after filtering "
        f"(correct={only_correct}, min_tool_calls={min_tool_calls})"
    )
    return filtered


def normalize_messages(example: dict) -> list[dict] | None:
    messages = example.get("messages", [])
    if not messages:
        return None

    if is_harmony_message_list(messages):
        return messages

    converted = convert_raw_trace_to_harmony(example)
    if converted is None:
        return None
    return converted["messages"]


def format_conversation_for_sft(
    example: dict,
    encoding,
    render_config: RenderConversationConfig,
    max_seq_len: int = 4096,
) -> dict | None:
    """Convert an example into token ids and assistant-only labels."""
    messages = normalize_messages(example)
    if not messages:
        return None

    try:
        harmony_messages = [Message.from_dict(msg) for msg in messages]
        conversation = Conversation.from_messages(harmony_messages)
        token_ids = encoding.render_conversation_for_training(conversation, render_config)
    except Exception:
        return None

    if len(token_ids) < 10 or len(token_ids) > max_seq_len:
        return None

    prefix_lengths = [0]
    try:
        for idx in range(len(harmony_messages)):
            prefix = Conversation.from_messages(harmony_messages[: idx + 1])
            prefix_lengths.append(len(encoding.render_conversation_for_training(prefix, render_config)))
    except Exception:
        return None

    labels = [-100] * len(token_ids)
    assistant_tokens = 0
    for idx, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        start = prefix_lengths[idx]
        end = prefix_lengths[idx + 1]
        labels[start:end] = token_ids[start:end]
        assistant_tokens += end - start

    if assistant_tokens == 0:
        return None

    return {
        "input_ids": token_ids,
        "labels": labels,
        "assistant_tokens": assistant_tokens,
    }


def build_dataset(
    data: list[dict],
    encoding,
    render_config: RenderConversationConfig,
    max_seq_len: int = 4096,
    val_size: int = 25,
    seed: int = 42,
) -> tuple[Dataset, Dataset]:
    """Build HuggingFace Dataset objects for training and validation."""

    rng = random.Random(seed)
    rng.shuffle(data)

    examples = []
    skipped = 0

    for ex in data:
        formatted = format_conversation_for_sft(ex, encoding, render_config, max_seq_len)
        if formatted is None:
            skipped += 1
            continue
        examples.append(formatted)

    print(f"Formatted {len(examples)} examples ({skipped} skipped due to length/errors)")

    if len(examples) < 2:
        raise ValueError("Need at least 2 trainable examples after formatting to build train/val splits.")

    if len(examples) <= val_size:
        print(f"WARNING: Only {len(examples)} examples, need at least {val_size + 1}")
        val_size = max(1, min(len(examples) - 1, len(examples) // 10 or 1))

    val_examples = examples[:val_size]
    train_examples = examples[val_size:]

    print(f"Train: {len(train_examples)}, Val: {len(val_examples)}")

    lengths = [len(ex["input_ids"]) for ex in train_examples]
    target_lengths = [ex["assistant_tokens"] for ex in train_examples]
    print(
        f"Token lengths - min: {min(lengths)}, max: {max(lengths)}, "
        f"avg: {sum(lengths)//len(lengths)}, median: {sorted(lengths)[len(lengths)//2]}"
    )
    print(
        f"Assistant target tokens - min: {min(target_lengths)}, max: {max(target_lengths)}, "
        f"avg: {sum(target_lengths)//len(target_lengths)}"
    )

    train_ds = Dataset.from_list(train_examples)
    val_ds = Dataset.from_list(val_examples)

    return train_ds, val_ds


class PromptMaskingCollator:
    """Pad pre-tokenized examples and preserve assistant-only labels."""

    def __init__(self, pad_id: int, max_seq_len: int = 4096):
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        max_len = min(max(len(f["input_ids"]) for f in features), self.max_seq_len)

        input_ids_batch = []
        labels_batch = []
        attention_mask_batch = []

        for f in features:
            ids = f["input_ids"][:max_len]
            labels = f["labels"][:max_len]

            pad_len = max_len - len(ids)
            padded_ids = ids + [self.pad_id] * pad_len
            attn_mask = [1] * len(ids) + [0] * pad_len
            padded_labels = labels + [-100] * pad_len

            input_ids_batch.append(padded_ids)
            labels_batch.append(padded_labels)
            attention_mask_batch.append(attn_mask)

        return {
            "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
            "labels": torch.tensor(labels_batch, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
        }


def infer_lora_target_modules(model, requested: list[str]) -> list[str]:
    if requested and requested != ["auto"]:
        return requested

    discovered = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if hasattr(module, "weight") and any(name.endswith(suffix) for suffix in COMMON_LORA_SUFFIXES)
    }
    if discovered:
        chosen = sorted(discovered)
        print(f"Auto-detected LoRA target modules: {chosen}")
        return chosen

    print(f"Falling back to default LoRA target modules: {DEFAULT_LORA_TARGETS}")
    return DEFAULT_LORA_TARGETS


def main():
    parser = argparse.ArgumentParser(
        description="Finetune GPT-OSS on Harmony-formatted math/tool traces with TRL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data_path", type=str, required=True, help="Path to raw traces or Harmony JSON")
    parser.add_argument("--max_seq_len", type=int, default=8192, help="Max sequence length for training")
    parser.add_argument("--val_size", type=int, default=25, help="Number of validation examples")
    parser.add_argument("--only_correct", action="store_true", default=True, help="Only keep correct examples")
    parser.add_argument("--include_incorrect", action="store_true", help="Keep incorrect examples too")
    parser.add_argument("--min_tool_calls", type=int, default=1, help="Minimum tool calls required")

    parser.add_argument("--model_path", type=str, required=True, help="Path to GPT-OSS model")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints/gptoss-harmony-sft",
        help="Output directory for checkpoints",
    )
    parser.add_argument("--trust_remote_code", action="store_true", default=True, help="Trust remote code")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")

    parser.add_argument("--full_finetune", action="store_true", help="Full finetuning (no LoRA)")
    parser.add_argument("--use_qlora", action="store_true", help="Use QLoRA (4-bit quantized base)")
    parser.add_argument("--lora_r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=128, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=["auto"],
        help="LoRA target modules or 'auto' to infer from the model",
    )

    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Warmup ratio")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--log_every", type=int, default=10, help="Log every N steps")
    parser.add_argument("--save_every", type=int, default=100, help="Save every N steps")
    parser.add_argument("--eval_every", type=int, default=50, help="Eval every N steps")
    parser.add_argument("--resume_from_checkpoint", action="store_true", help="Resume from latest checkpoint")

    parser.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16 training")
    parser.add_argument("--tf32", action="store_true", default=True, help="Use TF32 for matmuls")

    args = parser.parse_args()

    if args.include_incorrect:
        args.only_correct = False

    print(f"Loading tokenizer from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Loading Harmony encoding...")
    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    render_config = RenderConversationConfig(auto_drop_analysis=False)

    print(f"Loading data from {args.data_path}...")
    data = load_distillation_data(
        args.data_path,
        only_correct=args.only_correct,
        min_tool_calls=args.min_tool_calls,
    )

    train_ds, val_ds = build_dataset(
        data,
        encoding,
        render_config,
        max_seq_len=args.max_seq_len,
        val_size=args.val_size,
        seed=args.seed,
    )

    print(f"Loading model from {args.model_path}...")

    model_kwargs = {
        "torch_dtype": torch.bfloat16 if args.bf16 else torch.float32,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": args.trust_remote_code,
    }

    if args.use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    model.config.use_cache = False

    peft_config = None
    if not args.full_finetune:
        from peft import LoraConfig, TaskType

        target_modules = infer_lora_target_modules(model, args.lora_target_modules)

        if args.use_qlora:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        total = sum(p.numel() for p in model.parameters())
        print(f"LoRA config: r={args.lora_r}, alpha={args.lora_alpha}")
        print(f"Parameters: {total:,} total, will add LoRA adapters")

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.grad_clip,
        bf16=args.bf16,
        tf32=args.tf32,
        logging_steps=args.log_every,
        save_steps=args.save_every,
        eval_steps=args.eval_every,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        seed=args.seed,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
        max_seq_length=args.max_seq_len,
        dataset_text_field=None,
    )

    collator = PromptMaskingCollator(tokenizer.pad_token_id or 0, max_seq_len=args.max_seq_len)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        data_collator=collator,
    )

    print(f"\nStarting training...")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size} x {args.gradient_accumulation_steps} accumulation")
    print(f"  Effective batch: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  LR: {args.lr}")
    print(f"  Max seq len: {args.max_seq_len}")
    print(f"  Output: {args.output_dir}")

    resume = args.resume_from_checkpoint
    trainer.train(resume_from_checkpoint=resume if resume else None)

    print(f"\nSaving model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("\nFinal evaluation:")
    metrics = trainer.evaluate()
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nDone!")


if __name__ == "__main__":
    main()
