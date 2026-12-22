"""Optional Hugging Face + PEFT trainer for LoRA and QLoRA.

Nothing in this module is imported or downloaded until an owner explicitly
starts a run whose base spec uses the ``hf_peft`` backend. Compatibility (CUDA,
VRAM, packages) is checked before this module is called. Heavy dependencies are
imported lazily so the rest of MIE stays lightweight.

This code path requires the optional ``[training]`` extra and a CUDA GPU; it is
not exercised on CPU-only machines and the laboratory will refuse to start it
there instead of falling back silently.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mie.training.datasets import format_record
from mie.training.schemas import BaseModelSpec, TrainingConfig
from mie.training.tiny_lora import EvalMetrics


@dataclass
class HFCallbacks:
    on_checkpoint: Callable[[int, int, Path, float, EvalMetrics, bool], None]
    on_log: Callable[[str, str, int, int], None]
    on_progress: Callable[[int, int, int, int, int, int, float], None]


@dataclass
class HFTrainResult:
    base_eval: EvalMetrics
    final_eval: EvalMetrics
    train_loss: float
    best_step: int
    steps_completed: int
    train_examples: int
    validation_examples: int
    tokens_seen: int
    trainable_parameters: int
    train_seconds: float
    eval_seconds: float


def _format_texts(records: Sequence[dict[str, Any]]) -> list[str]:
    return [format_record(record, "chat") for record in records]


def _require_runtime() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import peft  # noqa: PLC0415
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - guarded by compatibility check
        raise RuntimeError(
            "Hugging Face/PEFT training requires the optional [training] extras"
        ) from exc
    return (
        torch,
        transformers,
        peft,
        (LoraConfig, get_peft_model, prepare_model_for_kbit_training),
        (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        ),
    )


def _target_linear_names(model: Any, torch: Any) -> list[str]:
    names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.endswith("lm_head"):
            names.add(name.split(".")[-1])
    return sorted(names)


def _build_token_dataset(
    tokenizer: Any,
    texts: list[str],
    max_seq_length: int,
    torch: Any,
) -> Any:
    class TokenDataset(torch.utils.data.Dataset):
        def __init__(self) -> None:
            self.items: list[list[int]] = []
            for text in texts:
                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_seq_length,
                    add_special_tokens=True,
                )
                input_ids = list(encoded["input_ids"])
                if len(input_ids) >= 2:
                    self.items.append(input_ids)
            if not self.items:
                raise ValueError("Dataset split produced no token sequences")

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return {"input_ids": self.items[index]}

    return TokenDataset()


def _collator(tokenizer: Any, torch: Any) -> Callable[[list[dict[str, list[int]]]], dict[str, Any]]:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for item in features:
            ids = item["input_ids"]
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(ids + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _evaluate(
    model: Any,
    dataset: Any,
    collate_fn: Callable[[list[dict[str, list[int]]]], dict[str, Any]],
    torch: Any,
    batch_size: int,
) -> EvalMetrics:
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    device = next(model.parameters()).device
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            mask = labels.ne(-100)
            tokens = int(mask.sum().item())
            if tokens == 0:
                continue
            total_loss += float(outputs.loss.item()) * tokens
            total_tokens += tokens
            predictions = logits.argmax(dim=-1)
            correct += int(((predictions == labels) & mask).sum().item())
    model.train()
    if total_tokens == 0:
        return EvalMetrics(loss=0.0, perplexity=1.0, accuracy=0.0)
    loss = total_loss / total_tokens
    return EvalMetrics(
        loss=loss,
        perplexity=math.exp(min(loss, 50.0)),
        accuracy=correct / total_tokens,
    )


def train_hf_lora(
    train_records: Sequence[dict[str, Any]],
    validation_records: Sequence[dict[str, Any]],
    config: TrainingConfig,
    spec: BaseModelSpec,
    run_dir: Path,
    callbacks: HFCallbacks,
) -> HFTrainResult:
    """Fine-tune a PEFT LoRA/QLoRA adapter against a real Hugging Face base."""
    if spec.repo_id is None:
        raise ValueError(f"{spec.model_id} has no Hugging Face repository id")
    if not torch_cuda_available():
        raise RuntimeError("CUDA is required for Hugging Face LoRA/QLoRA runs")

    torch, _transformers, _peft, peft_parts, hf_parts = _require_runtime()
    LoraConfig, get_peft_model, prepare_model_for_kbit_training = peft_parts
    (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    ) = hf_parts

    if config.max_seq_length > spec.context_length:
        raise ValueError("max_seq_length exceeds the base model context length")

    callbacks.on_log(
        "INFO",
        f"Loading base model {spec.repo_id} ({config.technique}); original weights stay frozen",
        0,
        0,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.repo_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantization_config = None
    if config.technique == "qlora":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    base_model = AutoModelForCausalLM.from_pretrained(
        spec.repo_id,
        torch_dtype=compute_dtype,
        device_map={"": 0},
        quantization_config=quantization_config,
    )
    base_model.config.use_cache = False
    if config.technique == "qlora":
        base_model = prepare_model_for_kbit_training(base_model)

    train_texts = _format_texts(train_records)
    val_texts = _format_texts(validation_records)
    train_dataset = _build_token_dataset(tokenizer, train_texts, config.max_seq_length, torch)
    val_dataset = _build_token_dataset(tokenizer, val_texts, config.max_seq_length, torch)
    collate_fn = _collator(tokenizer, torch)

    eval_started = time.perf_counter()
    base_eval = _evaluate(
        base_model, val_dataset, collate_fn, torch, max(1, min(config.batch_size, 8))
    )
    eval_seconds = time.perf_counter() - eval_started
    callbacks.on_log(
        "INFO",
        f"Base validation: loss={base_eval.loss:.6f}, perplexity={base_eval.perplexity:.3f}, "
        f"accuracy={base_eval.accuracy:.4f}",
        0,
        0,
    )

    target_modules = _target_linear_names(base_model, torch)
    if not target_modules:
        raise RuntimeError("No linear modules were found for LoRA adaptation")
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_config)
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    callbacks.on_log(
        "INFO",
        f"PEFT adapter attached: rank={config.lora_rank}, alpha={config.lora_alpha}, "
        f"trainable_params={trainable_parameters}, targets={','.join(target_modules)}",
        0,
        0,
    )

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "best_loss": float("inf"),
        "best_step": 0,
        "final_eval": base_eval,
        "last_train_loss": 0.0,
        "last_step": 0,
    }

    class LabCallback(TrainerCallback):
        def on_log(
            self,
            args: Any,
            trainer_state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            if logs and "loss" in logs:
                state["last_train_loss"] = float(logs["loss"])
            if trainer_state is not None:
                step = int(trainer_state.global_step)
                total = int(trainer_state.max_steps)
                epoch = int(trainer_state.epoch)
                state["last_step"] = step
                callbacks.on_progress(
                    step,
                    total,
                    epoch,
                    config.epochs,
                    step * config.batch_size,
                    step * config.batch_size * config.max_seq_length,
                    round(100.0 * step / max(total, 1), 2),
                )

        def _save(self, trainer: Any) -> None:
            step = int(trainer.state.global_step)
            epoch = int(trainer.state.epoch)
            eval_started_inner = time.perf_counter()
            val_eval = _evaluate(
                trainer.model,
                val_dataset,
                collate_fn,
                torch,
                max(1, min(config.batch_size, 8)),
            )
            state_eval_seconds[0] += time.perf_counter() - eval_started_inner
            # trainer evaluates the same number of validation tokens, so this is
            # directly comparable to the base loss.
            is_best = val_eval.loss < state["best_loss"] - 1e-12
            if is_best:
                state["best_loss"] = val_eval.loss
                state["best_step"] = step
            state["final_eval"] = val_eval
            target = checkpoints_dir / f"step_{step:05d}"
            trainer.model.save_pretrained(str(target))
            callbacks.on_checkpoint(
                step,
                epoch,
                target,
                float(state["last_train_loss"]),
                val_eval,
                is_best,
            )
            callbacks.on_log(
                "INFO",
                f"step {step} epoch {epoch}: train_loss={state['last_train_loss']:.6f}, "
                f"val_loss={val_eval.loss:.6f}, val_ppl={val_eval.perplexity:.3f}, "
                f"val_acc={val_eval.accuracy:.4f}" + (" [best]" if is_best else ""),
                step,
                epoch,
            )
            state["last_checkpoint_step"] = step

        def on_step_end(self, args: Any, trainer_state: Any, control: Any, **kwargs: Any) -> Any:
            step = int(trainer_state.global_step)
            if step % config.checkpoint_every == 0:
                self._save(self.trainer)
            return control

        def on_train_end(self, args: Any, trainer_state: Any, control: Any, **kwargs: Any) -> Any:
            step = int(trainer_state.global_step)
            if state.get("last_checkpoint_step") != step:
                self._save(self.trainer)
            return control

    state_eval_seconds = [eval_seconds]
    training_args = TrainingArguments(
        output_dir=str(run_dir / "hf_output"),
        per_device_train_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=config.seed,
        data_seed=config.seed,
        bf16=use_bf16,
        fp16=not use_bf16,
        remove_unused_columns=False,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        callbacks=[LabCallback()],
    )
    train_started = time.perf_counter()
    result = trainer.train()
    train_seconds = time.perf_counter() - train_started
    final_step = int(trainer.state.global_step)
    final_eval = state["final_eval"]
    return HFTrainResult(
        base_eval=base_eval,
        final_eval=final_eval,
        train_loss=float(result.training_loss),
        best_step=int(state["best_step"]),
        steps_completed=final_step,
        train_examples=len(train_texts),
        validation_examples=len(val_texts),
        tokens_seen=int(
            state.get("tokens_seen", final_step * config.batch_size * config.max_seq_length)
        ),
        trainable_parameters=trainable_parameters,
        train_seconds=train_seconds,
        eval_seconds=float(state_eval_seconds[0]),
    )


def torch_cuda_available() -> bool:
    """Return torch's real CUDA state without importing torch when unavailable."""
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch  # noqa: PLC0415
    except Exception:
        return False
    return bool(torch.cuda.is_available())


__all__ = ["HFCallbacks", "HFTrainResult", "train_hf_lora"]
