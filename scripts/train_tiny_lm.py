#!/usr/bin/env python
"""Train a small character-level language model from scratch.

This is the "train from scratch" path: a ~1M parameter decoder-only transformer
trained on the prepared dataset, fast enough to run on a CPU in under a minute.
It proves the pipeline end to end without downloading pretrained weights.

    python scripts/train_tiny_lm.py --dataset data/datasets/dataset-1/train.jsonl \
        --output-dir data/training/job-2 --steps 300
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny LM from scratch")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def corpus_from(path: Path) -> str:
    parts = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            parts.append(f"### Instruction:\n{row.get('instruction','')}\n### Response:\n{row.get('output','')}\n")
    return "\n".join(parts)


def main() -> int:
    args = parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    text = corpus_from(Path(args.dataset))
    if len(text) < 200:
        print("dataset too small for from-scratch training (need 200+ chars)", file=sys.stderr)
        return 2
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(len(data) * 0.9)
    train_data, val_data = data[:split], data[split:] if len(data) > split else data[-args.block_size - 1 :]

    def batch(source: torch.Tensor):
        if len(source) <= args.block_size + 1:
            source = torch.cat([source, source])
        ix = torch.randint(0, len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[i : i + args.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + args.block_size + 1] for i in ix])
        return x, y

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(args.n_embd, args.n_head, batch_first=True)
            self.ln1 = nn.LayerNorm(args.n_embd)
            self.ln2 = nn.LayerNorm(args.n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(args.n_embd, 4 * args.n_embd), nn.GELU(), nn.Linear(4 * args.n_embd, args.n_embd)
            )

        def forward(self, x):
            mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool), diagonal=1)
            attended, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
            x = x + attended
            return x + self.mlp(self.ln2(x))

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_emb = nn.Embedding(vocab_size, args.n_embd)
            self.pos_emb = nn.Embedding(args.block_size, args.n_embd)
            self.blocks = nn.Sequential(*[Block() for _ in range(args.n_layer)])
            self.ln = nn.LayerNorm(args.n_embd)
            self.head = nn.Linear(args.n_embd, vocab_size)

        def forward(self, idx, targets=None):
            positions = torch.arange(idx.size(1))
            x = self.token_emb(idx) + self.pos_emb(positions)
            x = self.blocks(x)
            logits = self.head(self.ln(x))
            if targets is None:
                return logits, None
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
            return logits, loss

    model = TinyLM()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    history = []
    for step in range(1, args.steps + 1):
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % max(1, args.steps // 10) == 0 or step == 1:
            history.append({"step": step, "train_loss": round(float(loss.item()), 4)})
            print(json.dumps(history[-1]))

    model.eval()
    with torch.no_grad():
        x, y = batch(val_data)
        _, val_loss = model(x, y)
    params = sum(p.numel() for p in model.parameters())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "stoi": stoi, "itos": itos, "args": vars(args)}, output_dir / "tiny_lm.pt")

    prompt = "### Instruction:\n"
    idx = torch.tensor([[stoi.get(c, 0) for c in prompt]])
    with torch.no_grad():
        for _ in range(80):
            logits, _ = model(idx[:, -args.block_size :])
            probs = F.softmax(logits[:, -1, :] / 0.8, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    sample = "".join(itos[int(i)] for i in idx[0])

    metrics = {
        "method": "tiny_from_scratch",
        "parameters": params,
        "vocab_size": vocab_size,
        "steps": args.steps,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "val_loss": round(float(val_loss.item()), 4),
        "val_perplexity": round(math.exp(min(20.0, float(val_loss.item()))), 3),
        "chars_in_corpus": len(text),
        "history": history,
        "sample": sample[:400],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
