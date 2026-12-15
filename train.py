"""
12_train_final_bpe.py -- same as 12_train_final.py, but using BPE instead
of char-level tokenization. See tokenizer_bpe.py / 08_bpe_tokenizer_notes.md
for how BPE works and how this integrates.

CHANGES vs 12_train_final.py:
  - CharTokenizer -> BPETokenizer. BPE training takes ~100s (pure python,
    naive O(num_merges x corpus_length) implementation -- see notes), so we
    cache merges to disk (bpe_merges.json) and only retrain if that cache
    is missing. Delete the file to force a retrain (e.g. after changing
    NUM_MERGES).
  - Checkpoint now stores 'merges' (dict, tuple keys -- torch.save/pickle
    handles this natively, no JSON conversion needed) and 'tokenizer_type'
    instead of 'stoi'/'itos'. vocab is NOT stored separately -- it's fully
    reconstructible from merges alone via BPETokenizer.from_merges().
  - Nothing else changes: same architecture, same training loop, same LR
    schedule. This isolates the tokenizer as the only variable, so the
    val-loss comparison against the char-level 1.6495 result is clean.

CHANGES vs previous version (RoPE Commit 2 integration):
  - model.forward() now returns a 3-tuple (logits, attn_weights_all,
    new_past_kv_list) instead of 2, since forward() supports KV-caching.
    All `logits, _ = model(x)` calls become `logits, _, _ = model(x)`.
  - RoPE cos/sin are no longer precomputed at the script level or stored
    on the model as top-level buffers -- each MultiHeadAttention now owns
    its own RotaryEmbedding with a self-growing cache. Nothing to change
    here specifically, but note block_size no longer hard-caps generation
    length the way it used to (see model.py generate()).
  - Added a cache/no-cache generation equivalence check before the sample
    generations, to catch any start_pos/RoPE indexing bug introduced by
    the refactor before trusting the printed output.
"""
import torch
import torch.nn.functional as F
import math
import time
import os

exec(open('model.py').read().split("if __name__")[0])  # reuse GPT
from tokenizer_bpe import BPETokenizer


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

    corpus_file = sys.argv[1] if len(sys.argv) > 1 else './Datasets/shakespeare.txt'
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    warmup_steps = int(sys.argv[3]) if len(sys.argv) > 3 else max(100, max_steps // 20)
    num_merges = int(sys.argv[4]) if len(sys.argv) > 4 else 500

    text = open(corpus_file).read()

    # ---- Tokenizer: load cached merges if present, else train and cache ----
    merges_cache_path = f'bpe_merges_{num_merges}.json'
    if os.path.exists(merges_cache_path):
        print(f"Loading cached BPE tokenizer from {merges_cache_path}")
        tok = BPETokenizer.load(merges_cache_path)
    else:
        print(f"No cache found, training BPE with {num_merges} merges "
              f"(this takes ~100s for the full corpus)...")
        t0 = time.time()
        tok = BPETokenizer.train(text, num_merges)
        print(f"BPE training done in {time.time()-t0:.1f}s")
        tok.save(merges_cache_path)
        print(f"Cached to {merges_cache_path}")

    data = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"Corpus length: {len(text)} chars -> {len(data)} tokens, vocab size: {tok.vocab_size}")

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    # ---- Architecture: the 'large' config from the scaling study (unchanged) ----
    d_model, num_heads, d_ff, num_layers = 192, 6, 768, 6
    block_size = 64
    batch_size = 16
    max_lr = 3e-3
    min_lr = 3e-4
    eval_interval = 200

    model = model.GPT(tok.vocab_size, d_model=d_model, num_heads=num_heads, d_ff=d_ff,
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
                logits, _, _ = model(x)  # updated: forward() now returns 3 values
                loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    best_val_loss = float('inf')
    checkpoint_path = 'Models/final_model_rope.pt'  # renamed so it doesn't collide with the old sinusoidal checkpoint
    start_time = time.time()

    print("\nStarting training...\n")
    for step in range(max_steps + 1):
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for g in optimizer.param_groups:
            g['lr'] = lr

        x, y = get_batch(train_data, block_size, batch_size, device)
        logits, _, _ = model(x)  # updated: forward() now returns 3 values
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
                    'tokenizer_type': 'bpe',
                    'merges': tok.merges,          # dict w/ tuple keys -- pickle handles this fine
                    'd_model': d_model, 'num_heads': num_heads,
                    'd_ff': d_ff, 'num_layers': num_layers,
                    'block_size': block_size,
                    'positional_scheme': 'rope',   # new: distinguishes this checkpoint from old sinusoidal ones
                }, checkpoint_path)

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s. Best val loss: {best_val_loss:.4f} "
          f"(checkpoint: {checkpoint_path})")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best checkpoint from step {checkpoint['step']}.\n")

    # ---- Cache/no-cache regression check ----
    # RoPE's start_pos handling only gets exercised on the cached generation
    # path, so this is the cheapest place to catch a subtle indexing bug
    # before trusting anything printed below.
    print("=" * 60)
    print("Cache / no-cache generation equivalence check")
    print("=" * 60)
    check_prompt = torch.tensor([tok.encode("ROMEO:")], dtype=torch.long, device=device)

    torch.manual_seed(123)
    out_no_cache = model.generate(check_prompt, max_new_tokens=30, temperature=1.0,
                                   top_k=None, top_p=None, use_cache=False)
    torch.manual_seed(123)
    out_cache = model.generate(check_prompt, max_new_tokens=30, temperature=1.0,
                                top_k=None, top_p=None, use_cache=True)

    if torch.equal(out_no_cache, out_cache):
        print("PASSED -- cached and non-cached generation match.\n")
    else:
        print("WARNING: cache/no-cache outputs differ -- check start_pos handling in RotaryEmbedding.apply().\n")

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