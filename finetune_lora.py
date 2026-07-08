"""
finetune_lora.py -- LoRA fine-tune a pretrained checkpoint on a new corpus.

Usage:
    python3 finetune_lora.py <base_checkpoint> <new_corpus_file> [max_steps] [r] [alpha]

    e.g. python3 finetune_lora.py final_model_bpe.pt holmes.txt 2000 8 16

CRITICAL DESIGN POINT: reuses the EXACT SAME tokenizer (same merges) that
was used to produce the base checkpoint. The token embedding table and
output head are FROZEN (they're not among the LoRA-wrapped layers), so if
you trained a fresh BPE vocab on the new corpus, token id 47 might mean
something completely different than it did during pretraining -- the frozen
embedding for id 47 would then be wrong for whatever the NEW tokenizer
thinks id 47 is. BPETokenizer.encode() already handles unseen text
gracefully (falls back to unmerged individual bytes for anything not
covered by the learned merges), so reusing the pretrained tokenizer works
correctly even though the new corpus has a different word/character
distribution than whatever the tokenizer was originally trained on.
"""
import sys
import os
import time
import torch
import torch.nn.functional as F

from model import GPT
from tokenizer_bpe import BPETokenizer
from lora import apply_lora, get_trainable_params, param_report


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    base_checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else 'final_model_bpe.pt'
    corpus_file = sys.argv[2] if len(sys.argv) > 2 else 'holmes.txt'
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    r = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    alpha = int(sys.argv[5]) if len(sys.argv) > 5 else 16

    # ---- Load pretrained checkpoint + its exact tokenizer ----
    checkpoint = torch.load(base_checkpoint_path, map_location=device)
    tok = BPETokenizer.from_merges(checkpoint['merges'])

    model = GPT(
        vocab_size=checkpoint['vocab_size'],
        d_model=checkpoint['d_model'], num_heads=checkpoint['num_heads'],
        d_ff=checkpoint['d_ff'], num_layers=checkpoint['num_layers'],
        max_len=checkpoint['block_size'], dropout=0.1
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    block_size = checkpoint['block_size']
    print(f"Loaded base checkpoint '{base_checkpoint_path}' "
          f"(step {checkpoint['step']}, val_loss {checkpoint['val_loss']:.4f})")

    # ---- Sample BEFORE adaptation, for comparison ----
    model.eval()
    prompt_text = "It was"
    prompt_ids = torch.tensor([tok.encode(prompt_text)], dtype=torch.long, device=device)
    with torch.no_grad():
        gen_before = model.generate(prompt_ids, max_new_tokens=100, temperature=0.8,
                                     top_k=40, top_p=0.9)
    sample_before = tok.decode(gen_before[0].tolist())

    # ---- Apply LoRA ----
    apply_lora(model, r=r, alpha=alpha)
    report = param_report(model)
    print(f"\nLoRA applied (r={r}, alpha={alpha}): {report['trainable_params']:,} trainable / "
          f"{report['total_params']:,} total ({report['trainable_pct']:.2f}%)")

    # ---- Load + encode new corpus with the SAME (frozen) tokenizer ----
    text = open(corpus_file, encoding='utf-8').read()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"Corpus '{corpus_file}': {len(text):,} chars -> {len(data):,} tokens "
          f"(vocab_size={tok.vocab_size}, reused from base checkpoint)")

    batch_size = 16
    optimizer = torch.optim.AdamW(get_trainable_params(model), lr=3e-3)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split, d in [('train', train_data), ('val', val_data)]:
            losses = torch.zeros(10)
            for k in range(10):
                x, y = get_batch(d, block_size, batch_size, device)
                logits, _, _ = model(x)
                losses[k] = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1)).item()
            out[split] = losses.mean().item()
        model.train()
        return out

    model.train()
    print(f"\nFine-tuning with LoRA for {max_steps} steps...\n")
    t0 = time.time()
    for step in range(max_steps):
        x, y = get_batch(train_data, block_size, batch_size, device)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, tok.vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(get_trainable_params(model), max_norm=1.0)
        optimizer.step()

        if step % 200 == 0:
            losses = estimate_loss()
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| {elapsed:.0f}s elapsed")

    total_time = time.time() - t0
    print(f"\nLoRA fine-tuning complete in {total_time:.0f}s")

    # ---- Sample AFTER adaptation ----
    model.eval()
    with torch.no_grad():
        gen_after = model.generate(prompt_ids, max_new_tokens=100, temperature=0.8,
                                    top_k=40, top_p=0.9)
    sample_after = tok.decode(gen_after[0].tolist())

    print(f"\n{'='*60}\nBEFORE LoRA, prompt {prompt_text!r}:\n{'='*60}")
    print(sample_before)
    print(f"\n{'='*60}\nAFTER LoRA fine-tuning on {corpus_file}, same prompt:\n{'='*60}")
    print(sample_after)

    # ---- Save LoRA-only checkpoint (just the adapter weights, much smaller) ----
    lora_state = {name: p for name, p in model.named_parameters() if p.requires_grad}
    adapter_path = f'lora_adapter_{os.path.splitext(os.path.basename(corpus_file))[0]}.pt'
    torch.save({
        'lora_state_dict': lora_state,
        'r': r, 'alpha': alpha,
        'base_checkpoint': base_checkpoint_path,
        'step': max_steps,
    }, adapter_path)

    full_size = os.path.getsize(base_checkpoint_path)
    adapter_size = os.path.getsize(adapter_path)
    print(f"\n{'='*60}\nCheckpoint size comparison:\n{'='*60}")
    print(f"  base checkpoint:  {full_size/1024:.1f} KB")
    print(f"  LoRA adapter:     {adapter_size/1024:.1f} KB  ({full_size/adapter_size:.1f}x smaller)")
    print(f"  saved to: {adapter_path}")


if __name__ == "__main__":
    torch.manual_seed(123)
    main()
