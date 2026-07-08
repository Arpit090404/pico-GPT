"""
lora.py -- applies LoRA to a pretrained GPT model's attention projections.

Usage:
    model = GPT(...)
    model.load_state_dict(checkpoint['model_state_dict'])   # load pretrained weights
    apply_lora(model, r=8, alpha=16)                         # wrap W_q/W_k/W_v/W_o, freeze rest
    trainable = get_trainable_params(model)                  # only A, B matrices
    optimizer = torch.optim.AdamW(trainable, lr=...)
    # ... fine-tune on new corpus ...
"""
import torch
import torch.nn as nn
from lora_linear import LoRALinear


def apply_lora(model, r=8, alpha=16, dropout=0.0, targets=('W_q', 'W_k', 'W_v', 'W_o')):
    """
    In-place: freezes ALL existing model parameters, then replaces the named
    Linear layers inside every MultiHeadAttention block with LoRALinear
    wrappers around the (now-frozen) original weights.

    Returns the model (same object, modified in place) for convenience.
    """
    # Step 1: freeze everything. LoRA layers will re-enable grad for their
    # own A/B params when constructed below (base_linear.weight stays frozen).
    for p in model.parameters():
        p.requires_grad = False

    # Step 2: walk every attention block, swap named target Linear layers
    for block in model.blocks:
        attn = block.attn
        for name in targets:
            original_linear = getattr(attn, name)
            assert isinstance(original_linear, nn.Linear), \
                f"{name} is not an nn.Linear, got {type(original_linear)}"
            wrapped = LoRALinear(original_linear, r=r, alpha=alpha, dropout=dropout)
            setattr(attn, name, wrapped)

    return model


def get_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def param_report(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total_params': total,
        'trainable_params': trainable,
        'frozen_params': total - trainable,
        'trainable_pct': 100 * trainable / total,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from model import GPT

    torch.manual_seed(0)

    # Use the actual 'large' architecture from 12_train_final.py
    vocab_size = 756
    model = GPT(vocab_size, d_model=192, num_heads=6, d_ff=768, num_layers=6,
                max_len=64, dropout=0.1)

    report_before = param_report(model)
    print("Before LoRA (all params trainable, as freshly constructed):")
    print(f"  total: {report_before['total_params']:,}")
    print(f"  trainable: {report_before['trainable_params']:,} "
          f"({report_before['trainable_pct']:.1f}%)")

    # ---- Test: output identical before/after wrapping (B initialized to zero) ----
    x_test = torch.randint(0, vocab_size, (1, 10))
    model.eval()
    with torch.no_grad():
        logits_before, _, _ = model(x_test)

    apply_lora(model, r=8, alpha=16)

    with torch.no_grad():
        logits_after, _, _ = model(x_test)

    print(f"\nTest: output identical immediately after applying LoRA (B=zeros)?")
    max_diff = (logits_before - logits_after).abs().max().item()
    print(f"  max diff: {max_diff:.2e}")
    print(f"  allclose: {torch.allclose(logits_before, logits_after, atol=1e-5)}")

    report_after = param_report(model)
    print(f"\nAfter LoRA (r=8, targeting W_q/W_k/W_v/W_o):")
    print(f"  total params:      {report_after['total_params']:,}")
    print(f"  trainable params:  {report_after['trainable_params']:,} "
          f"({report_after['trainable_pct']:.2f}%)")
    print(f"  frozen params:     {report_after['frozen_params']:,}")
    print(f"  reduction vs full fine-tune: "
          f"{report_before['total_params']/report_after['trainable_params']:.1f}x fewer "
          f"trainable params")
