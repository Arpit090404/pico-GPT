"""
Scaling experiment, COMPUTE-MATCHED version.

Instead of training every model size for the same number of STEPS (which
under-trains large models relative to their capacity), we scale steps so
every config processes roughly the same total COMPUTE.

Rough compute model (standard approximation, e.g. used in the Chinchilla
paper): FLOPs per training step ~ 6 * num_params * tokens_per_step
(the 6x accounts for one forward pass + two backward-pass-equivalent
passes, a widely used rule of thumb, not an exact count).

tokens_per_step = batch_size * block_size is FIXED across all configs, so
compute per step is proportional to num_params alone. To match TOTAL
compute across configs: steps ∝ 1 / num_params.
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


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def count_params(d_model, num_layers, num_heads, d_ff, vocab_size):
    """Compute param count WITHOUT building the model -- needed to decide
    step counts before training starts."""
    # embedding (tied with output head, so counted once) + per-layer params
    embed = vocab_size * d_model
    per_layer = 4 * d_model * d_model              # Q,K,V,O projections
    per_layer += 2 * d_model * d_ff                 # feedforward two linears
    per_layer += 4 * d_model                         # 2 LayerNorms (weight+bias each)
    total = embed + num_layers * per_layer + 2 * d_model  # + final LayerNorm
    return total


def run_one_config(name, d_model, num_layers, num_heads, d_ff, max_steps, warmup_steps,
                    tok, train_data, val_data, block_size, batch_size, max_lr, min_lr,
                    eval_interval, device):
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
    start_time = time.time()

    for step in range(max_steps + 1):
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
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
            if losses['val'] < best_val:
                best_val = losses['val']

    elapsed = time.time() - start_time
    est_compute = 6 * num_params * max_steps * batch_size * block_size
    print(f"[{name}] params={num_params:,}  steps={max_steps}  "
          f"best_val_loss={best_val:.4f}  time={elapsed:.1f}s  "
          f"est_compute={est_compute:.2e} FLOPs")

    return {
        'name': name, 'd_model': d_model, 'num_layers': num_layers,
        'num_heads': num_heads, 'd_ff': d_ff, 'num_params': num_params,
        'max_steps': max_steps, 'best_val_loss': best_val,
        'train_time_sec': elapsed, 'est_compute_flops': est_compute,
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

    base_configs = [
        dict(name='tiny',   d_model=32,  num_layers=2, num_heads=2, d_ff=128),
        dict(name='small',  d_model=64,  num_layers=4, num_heads=4, d_ff=256),
        dict(name='medium', d_model=128, num_layers=6, num_heads=4, d_ff=512),
        dict(name='large',  d_model=192, num_layers=6, num_heads=6, d_ff=768),
    ]

    # Reference compute budget: anchor to the LARGE model at REFERENCE_STEPS.
    # Every other config gets steps = compute_budget / its_own_params, so
    # every config processes approximately the same total compute.
    REFERENCE_STEPS = 600  # set lower via command-line arg for a quick test
    import sys
    if len(sys.argv) > 1:
        REFERENCE_STEPS = int(sys.argv[1])

    large_params = count_params(192, 6, 6, 768, tok.vocab_size)
    compute_budget = large_params * REFERENCE_STEPS

    results = []
    for cfg in base_configs:
        est_params = count_params(cfg['d_model'], cfg['num_layers'], cfg['num_heads'],
                                   cfg['d_ff'], tok.vocab_size)
        steps = max(20, int(compute_budget / est_params))  # floor of 20 steps
        warmup = max(10, steps // 15)
        print(f"{cfg['name']}: est_params={est_params:,} -> assigned {steps} steps")

        result = run_one_config(
            **cfg, max_steps=steps, warmup_steps=warmup,
            tok=tok, train_data=train_data, val_data=val_data,
            block_size=block_size, batch_size=batch_size,
            max_lr=max_lr, min_lr=min_lr, eval_interval=eval_interval, device=device
        )
        results.append(result)

    with open('scaling_compute_matched_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\nAll results (compute-matched):")
    for r in results:
        print(f"  {r['name']:8s} params={r['num_params']:>9,}  steps={r['max_steps']:>6}  "
              f"best_val_loss={r['best_val_loss']:.4f}")