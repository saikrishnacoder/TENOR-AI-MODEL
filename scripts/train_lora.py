#!/usr/bin/env python
"""LoRA / QLoRA / full fine-tuning of an open-weight model.

Runs as a separate process so the Django app never loads torch. Produces an
adapter and metrics.json in --output-dir.

Example:
    python scripts/train_lora.py --dataset data/datasets/dataset-1/train.jsonl \
        --base-model Qwen/Qwen2.5-0.5B-Instruct --output-dir data/training/job-1 --method lora --epochs 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune an open-weight model with LoRA/QLoRA")
    parser.add_argument("--dataset", required=True, help="train.jsonl with instruction/input/output rows")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", default="lora", choices=["lora", "qlora", "full"])
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row.get("instruction") and row.get("output"):
                    rows.append(row)
    return rows


def render_prompt(tokenizer, row: dict) -> str:
    user = row["instruction"] + (("\n\n" + row["input"]) if row.get("input") else "")
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False)
    except Exception:
        return f"### Instruction:\n{user}\n\n### Response:\n{row['output']}"


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.dataset))
    if len(rows) < 2:
        print(f"dataset needs at least 2 usable rows, found {len(rows)}", file=sys.stderr)
        return 2
    if args.dry_run:
        (output_dir / "metrics.json").write_text(json.dumps({"dry_run": True, "rows": len(rows)}), encoding="utf-8")
        return 0

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"device_map": None}
    if args.load_in_4bit and args.method == "qlora":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)

    if args.method in {"lora", "qlora"}:
        if args.method == "qlora":
            model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, peft_config)

    split = max(1, int(len(rows) * 0.9))
    train_rows, eval_rows = rows[:split], rows[split:] or rows[:1]

    def tokenize(batch_rows):
        texts = [render_prompt(tokenizer, row) for row in batch_rows]
        encoded = tokenizer(texts, truncation=True, max_length=args.max_length, padding=False)
        encoded["labels"] = [ids[:] for ids in encoded["input_ids"]]
        return encoded

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, data: list[dict]) -> None:
            self.items = tokenize(data)

        def __len__(self) -> int:
            return len(self.items["input_ids"])

        def __getitem__(self, index: int) -> dict:
            return {key: value[index] for key, value in self.items.items()}

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=device == "cpu",
        fp16=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_rows),
        eval_dataset=ListDataset(eval_rows),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    eval_metrics = trainer.evaluate()
    if args.method in {"lora", "qlora"}:
        model.save_pretrained(str(output_dir / "adapter"))
    else:
        model.save_pretrained(str(output_dir / "model"))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {
        "method": args.method,
        "base_model": args.base_model,
        "rows": len(rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "device": device,
        "eval_loss": eval_metrics.get("eval_loss"),
        "perplexity": (pow(2.718281828, eval_metrics["eval_loss"]) if eval_metrics.get("eval_loss") is not None else None),
        "train_metrics": trainer.state.log_history[-1] if trainer.state.log_history else {},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
