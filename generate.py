"""
08_generate_bpe.py -- same as 08_generate.py, but for a BPE-tokenized checkpoint.

CHANGES vs 08_generate.py:
  - Reads architecture dims (d_model, num_heads, d_ff, num_layers, block_size)
    FROM THE CHECKPOINT instead of hardcoding them. The original script
    hardcoded d_model=64/num_heads=4/d_ff=256/num_layers=4/max_len=32, which
    is a stale smaller config that doesn't match 12_train_final.py's actual
    'large' architecture (d_model=192/num_heads=6/d_ff=768/num_layers=6/
    block_size=64) -- would have thrown a shape-mismatch error loading
    final_model.pt regardless of the tokenizer change. The checkpoint
    already saves these fields, so reading them back is a one-line fix
    and makes this robust to future architecture changes too.
  - Fixed checkpoint filename: 'best_model.pt' -> matches whatever
    12_train_final_bpe.py actually saves ('final_model_bpe.pt'), passed
    as a CLI arg now instead of hardcoded, so it stays in sync going forward.
  - encode/decode go through BPETokenizer (rebuilt from checkpoint['merges']
    via BPETokenizer.from_merges()) instead of raw stoi/itos dict lookups.
    No more "character not in vocab" warnings needed -- BPE operates on
    UTF-8 bytes, so it can represent any character, even ones absent from
    the training corpus (it'll just fall back to unmerged individual bytes).
"""
import sys
import torch
from model import GPT
#exec(open('model.py').read().split("if __name__")[0])  # reuse GPT class
from tokenizer_bpe import BPETokenizer


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Architecture read FROM the checkpoint -- no more hardcoded stale values.
    model = GPT(
        vocab_size=checkpoint['vocab_size'],
        d_model=checkpoint['d_model'],
        num_heads=checkpoint['num_heads'],
        d_ff=checkpoint['d_ff'],
        num_layers=checkpoint['num_layers'],
        max_len=checkpoint['block_size'],
        dropout=0.1
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    tok = BPETokenizer.from_merges(checkpoint['merges'])

    print(f"Loaded checkpoint from step {checkpoint['step']}, val loss {checkpoint['val_loss']:.4f}")
    print(f"Architecture: d_model={checkpoint['d_model']}, num_heads={checkpoint['num_heads']}, "
          f"d_ff={checkpoint['d_ff']}, num_layers={checkpoint['num_layers']}, "
          f"block_size={checkpoint['block_size']}")
    return model, tok


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if len(sys.argv) < 2:
        print("Usage: python3 08_generate_bpe.py \"your prompt\" [max_new_tokens] [temperature] "
              "[top_k] [top_p] [checkpoint_path]")
        sys.exit(1)

    prompt_text = sys.argv[1]
    max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    top_k = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) > 0 else None
    top_p = float(sys.argv[5]) if len(sys.argv) > 5 and float(sys.argv[5]) > 0 else None
    checkpoint_path = sys.argv[6] if len(sys.argv) > 6 else 'Models/final_model_rope.pt'

    model, tok = load_model(checkpoint_path, device)

    prompt_ids = tok.encode(prompt_text)
    if not prompt_ids:
        print("Prompt encoded to zero tokens -- nothing to generate from.")
        sys.exit(1)

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                                top_k=top_k, top_p=top_p)

    print(f"\n--- Generated (temperature={temperature}, top_k={top_k}, top_p={top_p}) ---\n")
    print(tok.decode(generated[0].tolist()))