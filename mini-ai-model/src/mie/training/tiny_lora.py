"""Pure-Python LoRA trainer for the built-in tiny demonstrator.

The base model is a frozen uniform character-bigram prior (W0 = 0). LoRA adds a
low-rank matrix ``scale * A @ B`` (with B initialised to zero, so step 0 equals
the base model) and only A and B are trained. This is a real gradient-based
LoRA loop for verifying datasets, checkpoints, progress and comparison on CPU;
it is deliberately not presented as an LLM trainer.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from mie.training.datasets import format_record

ADAPTER_FORMAT = "mie-lora-adapter-v1"
VOCAB: tuple[str, ...] = ("<bos>",) + tuple(chr(code) for code in range(32, 127)) + ("\n", "\t")
CHAR_TO_ID: dict[str, int] = {ch: index for index, ch in enumerate(VOCAB[1:], start=1)}
BOS_ID = 0
UNKNOWN_ID = CHAR_TO_ID["?"]
VOCAB_SIZE = len(VOCAB)


@dataclass
class EvalMetrics:
    loss: float
    perplexity: float
    accuracy: float

    def as_dict(self) -> dict[str, float]:
        return {
            "loss": self.loss,
            "perplexity": self.perplexity,
            "accuracy": self.accuracy,
        }


@dataclass
class SavedCheckpoint:
    step: int
    epoch: int
    train_loss: float
    val_loss: float
    val_perplexity: float
    val_accuracy: float
    is_best: bool
    payload: dict[str, Any]


@dataclass
class TinyTrainResult:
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
    checkpoints: list[SavedCheckpoint]


def _softmax(row: list[float]) -> list[float]:
    peak = max(row)
    exps = [math.exp(value - peak) for value in row]
    total = sum(exps)
    return [value / total for value in exps]


def _log_softmax_row(
    context: int, a_rows: list[list[float]], b_rows: list[list[float]], scale: float, rank: int
) -> list[float]:
    row = [0.0] * VOCAB_SIZE
    a_row = a_rows[context]
    for k in range(rank):
        weight = a_row[k]
        if weight == 0.0:
            continue
        b_row = b_rows[k]
        for j in range(VOCAB_SIZE):
            row[j] += weight * b_row[j]
    row = [value * scale for value in row]
    peak = max(row)
    shifted = [value - peak for value in row]
    log_total = math.log(sum(math.exp(value) for value in shifted))
    return [value - log_total for value in shifted]


def init_adapter(rank: int, seed: int) -> tuple[list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    std = 1.0 / math.sqrt(VOCAB_SIZE)
    a_rows = [[rng.gauss(0.0, std) for _ in range(rank)] for _ in range(VOCAB_SIZE)]
    b_rows = [[0.0] * VOCAB_SIZE for _ in range(rank)]
    return a_rows, b_rows


def encode_text(text: str, max_seq_length: int) -> tuple[list[int], int]:
    """Byte-level-ish encoding to the fixed tiny vocabulary, truncated safely."""
    tokens = [BOS_ID]
    replaced = 0
    for ch in text:
        token = CHAR_TO_ID.get(ch)
        if token is None:
            replaced += 1
            token = UNKNOWN_ID
        tokens.append(token)
        if len(tokens) >= max_seq_length:
            break
    return tokens, replaced


def build_pairs(
    records: Sequence[dict[str, Any]],
    *,
    max_seq_length: int,
) -> tuple[list[tuple[int, int]], int, int]:
    """Return ``(context,target)`` character pairs, replaced chars and pair count."""
    pairs: list[tuple[int, int]] = []
    replaced_total = 0
    for record in records:
        text = format_record(record, "chat")
        tokens, replaced = encode_text(text, max_seq_length)
        replaced_total += replaced
        for index in range(len(tokens) - 1):
            pairs.append((tokens[index], tokens[index + 1]))
    return pairs, replaced_total, len(pairs)


def evaluate_pairs(
    pairs: Sequence[tuple[int, int]],
    a_rows: list[list[float]],
    b_rows: list[list[float]],
    rank: int,
    scale: float,
) -> EvalMetrics:
    if not pairs:
        return EvalMetrics(loss=0.0, perplexity=1.0, accuracy=0.0)
    total_nll = 0.0
    correct = 0
    for context, target in pairs:
        log_probs = _log_softmax_row(context, a_rows, b_rows, scale, rank)
        total_nll -= log_probs[target]
        best = max(range(VOCAB_SIZE), key=log_probs.__getitem__)
        if best == target:
            correct += 1
    loss = total_nll / len(pairs)
    return EvalMetrics(
        loss=loss,
        perplexity=math.exp(min(loss, 50.0)),
        accuracy=correct / len(pairs),
    )


def _train_step(
    batch: Sequence[tuple[int, int]],
    a_rows: list[list[float]],
    b_rows: list[list[float]],
    *,
    rank: int,
    scale: float,
    learning_rate: float,
    weight_decay: float,
) -> float:
    grad_a = [[0.0] * rank for _ in range(VOCAB_SIZE)]
    grad_b = [[0.0] * VOCAB_SIZE for _ in range(rank)]
    batch_size = len(batch)
    total_loss = 0.0
    inv_batch = 1.0 / batch_size

    for context, target in batch:
        log_probs = _log_softmax_row(context, a_rows, b_rows, scale, rank)
        total_loss -= log_probs[target]
        # dL/dlogits = (softmax - one_hot); softmax = exp(log_probs)
        grads = [math.exp(value) * inv_batch for value in log_probs]
        grads[target] -= inv_batch
        grads = [value * scale for value in grads]

        a_row = a_rows[context]
        for k in range(rank):
            b_row = b_rows[k]
            grad_a_row = grad_a[context]
            weight = a_row[k]
            grad_a_row[k] += sum(b_row[j] * grads[j] for j in range(VOCAB_SIZE))
            grad_b_row = grad_b[k]
            for j in range(VOCAB_SIZE):
                grad_b_row[j] += weight * grads[j]

    clip = 5.0
    for index in range(VOCAB_SIZE):
        a_row = a_rows[index]
        grad_row = grad_a[index]
        for k in range(rank):
            gradient = grad_row[k] + weight_decay * a_row[k]
            gradient = max(-clip, min(clip, gradient))
            a_row[k] -= learning_rate * gradient
    for k in range(rank):
        b_row = b_rows[k]
        grad_row = grad_b[k]
        for j in range(VOCAB_SIZE):
            gradient = grad_row[j] + weight_decay * b_row[j]
            gradient = max(-clip, min(clip, gradient))
            b_row[j] -= learning_rate * gradient

    return total_loss / batch_size


def adapter_payload(
    a_rows: list[list[float]],
    b_rows: list[list[float]],
    *,
    base_model_id: str,
    technique: str,
    rank: int,
    alpha: float,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": ADAPTER_FORMAT,
        "base_model_id": base_model_id,
        "technique": technique,
        "rank": rank,
        "alpha": alpha,
        "scale": alpha / rank,
        "vocab": list(VOCAB),
        "weights": {"A": a_rows, "B": b_rows},
        "metadata": metadata,
    }


def load_adapter(
    payload: dict[str, Any],
) -> tuple[list[list[float]], list[list[float]], int, float]:
    """Validate and return ``(A, B, rank, scale)`` from an adapter payload."""
    if not isinstance(payload, dict) or payload.get("format") != ADAPTER_FORMAT:
        raise ValueError("Not a supported MIE tiny-LoRA adapter payload")
    rank = int(payload.get("rank", 0))
    if rank < 1 or rank > 256:
        raise ValueError("Adapter rank is out of range")
    if payload.get("vocab") != list(VOCAB):
        raise ValueError("Adapter vocabulary does not match this MIE build")
    scale = float(payload.get("scale", 0.0))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Adapter scale is invalid")
    weights = payload.get("weights")
    if not isinstance(weights, dict):
        raise ValueError("Adapter weights are missing")
    a_rows = weights.get("A")
    b_rows = weights.get("B")
    if (
        not isinstance(a_rows, list)
        or not isinstance(b_rows, list)
        or len(a_rows) != VOCAB_SIZE
        or len(b_rows) != rank
    ):
        raise ValueError("Adapter weight shapes are invalid")
    for row in a_rows:
        if (
            not isinstance(row, list)
            or len(row) != rank
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in row)
        ):
            raise ValueError("Adapter A matrix contains invalid values")
    for row in b_rows:
        if (
            not isinstance(row, list)
            or len(row) != VOCAB_SIZE
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in row)
        ):
            raise ValueError("Adapter B matrix contains invalid values")
    return a_rows, b_rows, rank, scale


def evaluate_adapter(
    validation_records: Sequence[dict[str, Any]],
    payload: dict[str, Any],
    *,
    max_seq_length: int,
) -> EvalMetrics:
    """Re-evaluate a saved adapter on the same validation records and decoding."""
    a_rows, b_rows, rank, scale = load_adapter(payload)
    pairs, _, _ = build_pairs(validation_records, max_seq_length=max_seq_length)
    return evaluate_pairs(pairs, a_rows, b_rows, rank, scale)


CheckpointCallback = Callable[[SavedCheckpoint], None]
LogCallback = Callable[[str, str, int, int], None]
ProgressCallback = Callable[[int, int, int, int, int, int, float], None]


def train_tiny_lora(
    train_records: Sequence[dict[str, Any]],
    validation_records: Sequence[dict[str, Any]],
    *,
    base_model_id: str,
    lora_rank: int,
    lora_alpha: float,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    max_seq_length: int,
    max_steps: int,
    checkpoint_every: int,
    weight_decay: float,
    seed: int,
    metadata: dict[str, Any],
    on_checkpoint: CheckpointCallback | None = None,
    on_log: LogCallback | None = None,
    on_progress: ProgressCallback | None = None,
) -> TinyTrainResult:
    import time

    def log(level: str, message: str, step: int = 0, epoch: int = 0) -> None:
        if on_log is not None:
            on_log(level, message, step, epoch)

    train_pairs, train_replaced, _ = build_pairs(train_records, max_seq_length=max_seq_length)
    val_pairs, val_replaced, _ = build_pairs(validation_records, max_seq_length=max_seq_length)
    if not train_pairs:
        raise ValueError("Training split produced no token pairs")
    if not val_pairs:
        raise ValueError("Validation split produced no token pairs")

    scale = lora_alpha / lora_rank
    # Step 0 adapter: B is zero, so this equals the frozen base prior exactly.
    base_a = [[0.0] * lora_rank for _ in range(VOCAB_SIZE)]
    base_b = [[0.0] * VOCAB_SIZE for _ in range(lora_rank)]
    eval_start = time.perf_counter()
    base_eval = evaluate_pairs(val_pairs, base_a, base_b, lora_rank, scale)
    a_rows, b_rows = init_adapter(lora_rank, seed)
    initial_eval = evaluate_pairs(val_pairs, a_rows, b_rows, lora_rank, scale)
    eval_seconds = time.perf_counter() - eval_start
    if abs(initial_eval.loss - base_eval.loss) > 1e-9:
        raise RuntimeError("LoRA initialisation changed the base model output")

    steps_per_epoch = math.ceil(len(train_pairs) / batch_size)
    total_steps = min(max_steps, steps_per_epoch * epochs)
    trainable_parameters = 2 * VOCAB_SIZE * lora_rank
    log(
        "INFO",
        f"Tiny LoRA start: {len(train_pairs)} train pairs, {len(val_pairs)} validation pairs, "
        f"{steps_per_epoch} steps/epoch, total_steps={total_steps}, rank={lora_rank}, "
        f"scale={scale:.3f}, trainable_params={trainable_parameters}",
        0,
        0,
    )
    if train_replaced or val_replaced:
        log(
            "WARNING",
            f"Replaced {train_replaced + val_replaced} character(s) outside the tiny "
            "vocabulary with '?'",
            0,
            0,
        )
    log(
        "INFO",
        f"Base validation (uniform prior): loss={base_eval.loss:.6f}, "
        f"perplexity={base_eval.perplexity:.3f}, accuracy={base_eval.accuracy:.4f}",
        0,
        0,
    )

    rng = random.Random(seed)
    best_val_loss = float("inf")
    best_step = 0
    checkpoints: list[SavedCheckpoint] = []
    current_epoch = 0
    step = 0
    tokens_seen = 0
    train_start = time.perf_counter()
    interval_loss_sum = 0.0
    interval_steps = 0
    latest_train_loss = 0.0
    final_eval = base_eval

    def emit_checkpoint(epoch_value: int) -> None:
        nonlocal eval_seconds, best_val_loss, best_step, final_eval
        eval_started = time.perf_counter()
        val_eval = evaluate_pairs(val_pairs, a_rows, b_rows, lora_rank, scale)
        eval_seconds += time.perf_counter() - eval_started
        final_eval = val_eval
        is_best = val_eval.loss < best_val_loss - 1e-12
        if is_best:
            best_val_loss = val_eval.loss
            best_step = step
        payload = adapter_payload(
            a_rows,
            b_rows,
            base_model_id=base_model_id,
            technique="lora",
            rank=lora_rank,
            alpha=lora_alpha,
            metadata={**metadata, "step": step, "epoch": epoch_value},
        )
        checkpoint = SavedCheckpoint(
            step=step,
            epoch=epoch_value,
            train_loss=latest_train_loss,
            val_loss=val_eval.loss,
            val_perplexity=val_eval.perplexity,
            val_accuracy=val_eval.accuracy,
            is_best=is_best,
            payload=payload,
        )
        checkpoints.append(checkpoint)
        if on_checkpoint is not None:
            on_checkpoint(checkpoint)
        log(
            "INFO",
            f"step {step}/{total_steps} epoch {epoch_value}: train_loss={latest_train_loss:.6f}, "
            f"val_loss={val_eval.loss:.6f}, val_ppl={val_eval.perplexity:.3f}, "
            f"val_acc={val_eval.accuracy:.4f}" + (" [best]" if is_best else ""),
            step,
            epoch_value,
        )

    stop = False
    for epoch in range(1, epochs + 1):
        if stop:
            break
        current_epoch = epoch
        epoch_pairs = list(train_pairs)
        rng.shuffle(epoch_pairs)
        for start in range(0, len(epoch_pairs), batch_size):
            batch = epoch_pairs[start : start + batch_size]
            step += 1
            cosine = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(total_steps, 1)))
            step_lr = learning_rate * (0.1 + 0.9 * cosine)
            loss = _train_step(
                batch,
                a_rows,
                b_rows,
                rank=lora_rank,
                scale=scale,
                learning_rate=step_lr,
                weight_decay=weight_decay,
            )
            interval_loss_sum += loss
            interval_steps += 1
            tokens_seen += len(batch)
            if on_progress is not None:
                on_progress(
                    step,
                    total_steps,
                    epoch,
                    epochs,
                    tokens_seen,
                    tokens_seen,
                    round(100.0 * step / total_steps, 2),
                )
            if step % checkpoint_every == 0 or step >= total_steps:
                latest_train_loss = interval_loss_sum / max(interval_steps, 1)
                interval_loss_sum = 0.0
                interval_steps = 0
                emit_checkpoint(epoch)
                if step >= total_steps:
                    stop = True
                    break
        if (
            not stop
            and current_epoch == epochs
            and (not checkpoints or checkpoints[-1].step != step)
        ):
            latest_train_loss = interval_loss_sum / max(interval_steps, 1)
            interval_loss_sum = 0.0
            interval_steps = 0
            emit_checkpoint(current_epoch)

    train_seconds = time.perf_counter() - train_start
    if not checkpoints:
        latest_train_loss = interval_loss_sum / max(interval_steps, 1)
        emit_checkpoint(max(current_epoch, 1))

    return TinyTrainResult(
        base_eval=base_eval,
        final_eval=final_eval,
        train_loss=latest_train_loss,
        best_step=best_step,
        steps_completed=step,
        train_examples=len(train_records),
        validation_examples=len(validation_records),
        tokens_seen=tokens_seen,
        trainable_parameters=trainable_parameters,
        train_seconds=train_seconds,
        eval_seconds=eval_seconds,
        checkpoints=checkpoints,
    )


__all__ = [
    "ADAPTER_FORMAT",
    "BOS_ID",
    "CHAR_TO_ID",
    "UNKNOWN_ID",
    "VOCAB",
    "VOCAB_SIZE",
    "EvalMetrics",
    "SavedCheckpoint",
    "TinyTrainResult",
    "adapter_payload",
    "build_pairs",
    "encode_text",
    "evaluate_adapter",
    "evaluate_pairs",
    "init_adapter",
    "load_adapter",
    "train_tiny_lora",
]
