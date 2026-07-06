"""
Scaling experiment, TRAIN-TO-CONVERGENCE version.

Instead of a fixed step count OR a fixed compute budget, each model size
trains until ITS OWN val loss stops improving (early stopping via
patience), capped by a safety max_steps. This shows each model's actual
ceiling on this corpus, rather than a snapshot at an arbitrary point.
"""
import torch
import torch.nn.functional as F
import math
import json
import time

exec(open('model.py').read().split("if __name__")[0])


class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return ''.join(self.itos[i] for i in ids)


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


def get_lr(step, warmup_steps, decay_steps, max_lr, min_lr):
    """Same warmup+cosine shape, but decay_steps is a MOVING TARGET here --
    since we don't know in advance how long training will run (early
    stopping decides that), we decay over a generous fixed horizon and
    simply stop early if patience runs out first. This is a reasonable
    approximation, though real train-to-convergence setups sometimes use
    a constant LR with a separate decay-on-plateau scheduler instead."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > decay_steps:
        return min_lr
    progress = (step - warmup_steps) / (decay_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def run_one_config(name, d_model, num_layers, num_heads, d_ff, tok, train_data, val_data,
                    block_size, batch_size, warmup_steps, decay_steps, max_lr, min_lr,
                    eval_interval, patience, safety_max_steps, device):
    torch.manual_seed(42)
    model = GPT(tok.vocab_size, d_model=d_model, num_heads=num_heads, d_ff=d_ff,
                num_layers=num_layers, max_len=block_size, dropout=0.1).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split, d in [('train', train_data), ('val', val_data)]:
            losses = torch.zeros(10)
            for k in range(10):
                x, y = get_batch(d, block_size, batch_size, device)
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    best_val = float('inf')
    best_step = 0
    evals_since_improvement = 0
    start_time = time.time()
    step = 0
    stopped_reason = 'safety_cap'

    while step <= safety_max_steps:
        lr = get_lr(step, warmup_steps, decay_steps, max_lr, min_lr)
        for g in optimizer.param_groups:
            g['lr'] = lr

        x, y = get_batch(train_data, block_size, batch_size, device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % eval_interval == 0:
            losses = estimate_loss()
            if losses['val'] < best_val - 1e-4:  # small threshold avoids
                                                   # noise-driven "improvements"
                best_val = losses['val']
                best_step = step
                evals_since_improvement = 0
            else:
                evals_since_improvement += 1

            if evals_since_improvement >= patience:
                stopped_reason = 'early_stop (plateau)'
                break

        step += 1

    elapsed = time.time() - start_time
    print(f"[{name}] params={num_params:,}  stopped_at_step={step}  "
          f"best_step={best_step}  best_val_loss={best_val:.4f}  "
          f"reason={stopped_reason}  time={elapsed:.1f}s")

    return {
        'name': name, 'd_model': d_model, 'num_layers': num_layers,
        'num_heads': num_heads, 'd_ff': d_ff, 'num_params': num_params,
        'stopped_at_step': step, 'best_step': best_step,
        'best_val_loss': best_val, 'stopped_reason': stopped_reason,
        'train_time_sec': elapsed,
    }


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    text = open('shakespeare.txt').read()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    block_size = 32
    batch_size = 16
    max_lr = 3e-3
    min_lr = 3e-4
    eval_interval = 100
    patience = 5          # stop after 5 evals (500 steps) with no improvement
    decay_steps = 6000    # generous cosine horizon; early stop usually fires first
    warmup_steps = 200
    safety_max_steps = 6000  # hard cap so a config can never run forever

    import sys
    if len(sys.argv) > 1:
        safety_max_steps = int(sys.argv[1])
        decay_steps = safety_max_steps

    configs = [
        dict(name='tiny',   d_model=32,  num_layers=2, num_heads=2, d_ff=128),
        dict(name='small',  d_model=64,  num_layers=4, num_heads=4, d_ff=256),
        dict(name='medium', d_model=128, num_layers=6, num_heads=4, d_ff=512),
        dict(name='large',  d_model=192, num_layers=6, num_heads=6, d_ff=768),
    ]

    results = []
    for cfg in configs:
        result = run_one_config(
            **cfg, tok=tok, train_data=train_data, val_data=val_data,
            block_size=block_size, batch_size=batch_size,
            warmup_steps=warmup_steps, decay_steps=decay_steps,
            max_lr=max_lr, min_lr=min_lr, eval_interval=eval_interval,
            patience=patience, safety_max_steps=safety_max_steps, device=device
        )
        results.append(result)

    with open('scaling_convergence_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\nAll results (train-to-convergence):")
    for r in results:
        print(f"  {r['name']:8s} params={r['num_params']:>9,}  "
              f"best_step={r['best_step']:>5}  best_val_loss={r['best_val_loss']:.4f}  "
              f"({r['stopped_reason']})")