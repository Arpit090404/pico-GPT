"""
Generate text from a saved checkpoint -- no training involved.

Usage:
    python3 08_generate.py "prompt" [max_new_tokens] [temperature] [top_k] [top_p]

    top_k / top_p: pass 0 to disable either. Examples:
      python3 08_generate.py "ROMEO:" 150 0.8 40 0      # top-k=40 only
      python3 08_generate.py "ROMEO:" 150 0.8 0 0.9     # top-p=0.9 only
      python3 08_generate.py "ROMEO:" 150 0.8 0 0       # plain sampling (old behavior)
"""
import sys
import torch

exec(open('model.py').read().split("if __name__")[0])  # reuse GPT class


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Rebuild the model with the SAME architecture used at training time.
    # These must match 07_train.py's settings exactly -- the checkpoint only
    # stores weight VALUES, not the architecture shape, so if these numbers
    # don't match what was trained, load_state_dict will fail with a shape
    # mismatch error.
    model = GPT(
        vocab_size=checkpoint['vocab_size'],
        d_model=64, num_heads=4, d_ff=256, num_layers=4, max_len=32,
        dropout=0.1
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # disables dropout for generation -- we want deterministic
                  # behavior from the network itself, with only the sampling
                  # step (temperature/multinomial) providing randomness.

    stoi = checkpoint['stoi']
    itos = checkpoint['itos']

    print(f"Loaded checkpoint from step {checkpoint['step']}, val loss {checkpoint['val_loss']:.4f}")
    return model, stoi, itos


def encode(text, stoi):
    """Any character not in the training vocabulary gets silently skipped
    with a warning -- this WILL happen if your prompt uses characters the
    model never saw during training (e.g. a digit or symbol absent from
    Shakespeare's text)."""
    ids = []
    for ch in text:
        if ch in stoi:
            ids.append(stoi[ch])
        else:
            print(f"Warning: character {ch!r} not in vocabulary, skipping.")
    return ids


def decode(ids, itos):
    return ''.join(itos[i] for i in ids)


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if len(sys.argv) < 2:
        print("Usage: python3 08_generate.py \"your prompt\" [max_new_tokens] [temperature]")
        sys.exit(1)

    prompt_text = sys.argv[1]
    max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    top_k = int(sys.argv[4]) if len(sys.argv) > 4 and int(sys.argv[4]) > 0 else None
    top_p = float(sys.argv[5]) if len(sys.argv) > 5 and float(sys.argv[5]) > 0 else None

    model, stoi, itos = load_model('best_model.pt', device)

    prompt_ids = encode(prompt_text, stoi)
    if not prompt_ids:
        print("Prompt encoded to zero tokens -- nothing to generate from.")
        sys.exit(1)

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature,
                                top_k=top_k, top_p=top_p)

    print(f"\n--- Generated (temperature={temperature}, top_k={top_k}, top_p={top_p}) ---\n")
    print(decode(generated[0].tolist(), itos))