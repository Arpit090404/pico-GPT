"""
The "real" model -- informed by the scaling study (09/10/11).

Architecture choice: the 'large' config (d_model=192, num_layers=6,
num_heads=6, d_ff=768, ~2.68M params). The train-to-convergence experiment
showed this had the best ceiling (val loss 1.9346) of all four sizes WHEN
given enough compute -- the earlier compute-matched result that favored
smaller models was an artifact of an undersized, arbitrarily-anchored
compute budget, not evidence that large is worse (see
scaling_study_3way_notes.md for the full reasoning).

Two more changes vs. earlier runs:
  - block_size doubled (32 -> 64): more context per prediction, since
    Shakespeare's structure (meter, speaker labels, multi-line thoughts)
    benefits from more history than a 32-char window captures.
  - LR schedule's decay horizon is set to EXACTLY max_steps, avoiding the
    schedule-mismatch problem that likely hurt the 'tiny' model in the
    train-to-convergence experiment (early-stopped before its LR had
    actually annealed).
"""
import torch
import torch.nn.functional as F
import math
import time

exec(open('model.py').read().split("if __name__")[0])  # reuse GPT (with top-k/top-p generate)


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


def train():
    import sys
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    corpus_file = sys.argv[1] if len(sys.argv) > 1 else 'shakespeare.txt'
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    warmup_steps = int(sys.argv[3]) if len(sys.argv) > 3 else max(100, max_steps // 20)

    text = open(corpus_file).read()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"Corpus length: {len(text)} chars, vocab size: {tok.vocab_size}")

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    # ---- Architecture: the 'large' config from the scaling study ----
    d_model, num_heads, d_ff, num_layers = 192, 6, 768, 6
    block_size = 64          # doubled from earlier runs
    batch_size = 16
    max_lr = 3e-3
    min_lr = 3e-4
    eval_interval = 200

    model = GPT(tok.vocab_size, d_model=d_model, num_heads=num_heads, d_ff=d_ff,
                num_layers=num_layers, max_len=block_size, dropout=0.1).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Training for {max_steps} steps, warmup {warmup_steps}, block_size {block_size}")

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

    best_val_loss = float('inf')
    checkpoint_path = 'final_model.pt'
    start_time = time.time()

    print("\nStarting training...\n")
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
            improved = losses['val'] < best_val_loss
            marker = "  <- new best" if improved else ""
            elapsed = time.time() - start_time
            print(f"step {step:5d} | lr {lr:.5f} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | {elapsed:.0f}s elapsed{marker}")

            if improved:
                best_val_loss = losses['val']
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'step': step,
                    'val_loss': best_val_loss,
                    'vocab_size': tok.vocab_size,
                    'stoi': tok.stoi,
                    'itos': tok.itos,
                    'd_model': d_model, 'num_heads': num_heads,
                    'd_ff': d_ff, 'num_layers': num_layers,
                    'block_size': block_size,
                }, checkpoint_path)

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s. Best val loss: {best_val_loss:.4f} "
          f"(checkpoint: {checkpoint_path})")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best checkpoint from step {checkpoint['step']}.\n")

    print("=" * 60)
    print("Sample generations (best checkpoint, top_k=40, top_p=0.9):")
    print("=" * 60)
    for prompt_text, temp in [("ROMEO:", 0.7), ("The king", 0.8), ("What is", 0.9)]:
        prompt_ids = torch.tensor([tok.encode(prompt_text)], dtype=torch.long, device=device)
        generated = model.generate(prompt_ids, max_new_tokens=200, temperature=temp,
                                    top_k=40, top_p=0.9)
        print(f"\n--- prompt: {prompt_text!r}, temperature={temp} ---")
        print(tok.decode(generated[0].tolist()))

    return model, tok


if __name__ == "__main__":
    torch.manual_seed(42)
    model, tok = train()