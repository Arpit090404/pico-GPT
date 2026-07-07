"""
Ablation study: architecture size x context length.

The final model bundled THREE changes at once vs. earlier runs:
  1. bigger architecture (large: 2.68M params vs small: 203K params)
  2. longer context (block_size=64 vs 32)
  3. a properly LR-schedule-matched training run

This script isolates (1) and (2) with a clean 2x2 design, holding steps,
warmup, LR bounds, corpus, and seed identical across all four cells.
(3) is NOT a variable here -- every cell uses a schedule matched to its own
step count, same as the final run, so schedule-matching is controlled for
rather than varied.

The (large, block_size=64) cell is NOT rerun here -- it's exactly the
final model run already completed (12_train_final.py), val loss 1.6495
at step 7000. Only the other three cells need to be run:
  (small, 32), (small, 64), (large, 32)

Usage:
    python3 13_ablation.py small 32
    python3 13_ablation.py small 64
    python3 13_ablation.py large 32
"""
import torch
import torch.nn.functional as F
import math
import time
import sys
import json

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


ARCH_CONFIGS = {
    'small': dict(d_model=64,  num_heads=4, d_ff=256, num_layers=4),  # 203K params
    'large': dict(d_model=192, num_heads=6, d_ff=768, num_layers=6),  # 2.68M params
}


def run_ablation_cell(arch_name, block_size, max_steps=8000, warmup_steps=400,
                       corpus_file='shakespeare.txt'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Ablation cell: arch={arch_name}, block_size={block_size}, "
          f"steps={max_steps}, warmup={warmup_steps}")

    text = open(corpus_file).read()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    torch.manual_seed(42)  # SAME seed as final run and all scaling experiments
    arch = ARCH_CONFIGS[arch_name]
    model = GPT(tok.vocab_size, d_model=arch['d_model'], num_heads=arch['num_heads'],
                d_ff=arch['d_ff'], num_layers=arch['num_layers'],
                max_len=block_size, dropout=0.1).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,}")

    batch_size = 16
    max_lr, min_lr = 3e-3, 3e-4
    eval_interval = 200

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split, d in [('train', train_data), ('val', val_data)]:
            losses = torch.zeros(20)
            for k in range(20):
                x, y = get_batch(d, block_size, batch_size, device)
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    best_val = float('inf')
    best_step = 0
    start = time.time()

    for step in range(max_steps + 1):
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)  # matched to max_steps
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
                best_step = step
            elapsed = time.time() - start
            print(f"  step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.0f}s")

    elapsed = time.time() - start
    result = {
        'arch': arch_name, 'block_size': block_size, 'num_params': num_params,
        'best_val_loss': best_val, 'best_step': best_step, 'total_time_sec': elapsed,
    }
    print(f"\nCell result: arch={arch_name} block_size={block_size} "
          f"params={num_params:,} best_val_loss={best_val:.4f} (step {best_step})")

    # Append to a running results file so all cells accumulate in one place
    results_file = 'ablation_results.json'
    try:
        with open(results_file) as f:
            all_results = json.load(f)
    except FileNotFoundError:
        all_results = []
    all_results.append(result)
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 13_ablation.py <small|large> <32|64> [max_steps] [warmup_steps]")
        sys.exit(1)

    arch_name = sys.argv[1]
    block_size = int(sys.argv[2])
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    warmup_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 400

    run_ablation_cell(arch_name, block_size, max_steps, warmup_steps)