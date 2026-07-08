"""
LoRALinear -- wraps a frozen nn.Linear and adds a trainable low-rank
correction: output = frozen_linear(x) + scaling * (x @ A @ B)

Where:
  A: (in_features, r)   -- init: small random (Kaiming/normal)
  B: (r, out_features)  -- init: ZEROS

Why B is initialized to zero, specifically (not A): at the very start of
fine-tuning, we want the adapted model to behave IDENTICALLY to the
pretrained model (delta = 0), so training starts from the known-good
pretrained behavior rather than a random perturbation of it. Since
delta = A @ B, having EITHER A or B be all-zeros forces delta=0 at init.
The convention (from the LoRA paper) is to zero B specifically: A gets a
small random init so gradients flowing into A are non-zero from step 1
(if A were also zero, dL/dA would be zero on the first step too, since
dL/dA depends on B being non-zero -- everything would be stuck at 0
for a step). Zeroing B alone gives A a "target" to push against
immediately while still guaranteeing delta=0 at init.
"""
import torch
import torch.nn as nn
import math


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.scaling = alpha / r  # standard LoRA scaling, keeps update magnitude
                                   # roughly comparable across different r choices

        # Freeze the original weight -- this is the whole point of LoRA:
        # the pretrained knowledge stays untouched.
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        # Low-rank adapter matrices -- these ARE trainable.
        self.A = nn.Parameter(torch.empty(self.in_features, r))
        self.B = nn.Parameter(torch.zeros(r, self.out_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # small random, not zero

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base_out = self.base_linear(x)
        lora_out = self.dropout(x) @ self.A @ self.B * self.scaling
        return base_out + lora_out

    def trainable_parameters(self):
        return [self.A, self.B]


if __name__ == "__main__":
    torch.manual_seed(0)

    base = nn.Linear(8, 8, bias=False)
    lora = LoRALinear(base, r=2, alpha=4)

    x = torch.randn(3, 8)

    # ---- Test 1: at init, LoRA output should EXACTLY match the base linear ----
    # (since B is all zeros, delta = x @ A @ B = 0 regardless of A or x)
    with torch.no_grad():
        base_out = base(x)
        lora_out = lora(x)
    print("Test 1: LoRA output == base output at init (B=zeros)?")
    print("  max diff:", (base_out - lora_out).abs().max().item())
    print("  exact match:", torch.equal(base_out, lora_out))

    # ---- Test 2: base weight never gets a gradient, A and B do ----
    lora.zero_grad()
    out = lora(x)
    loss = out.sum()
    loss.backward()
    print("\nTest 2: gradient flow")
    print("  base_linear.weight.grad is None (frozen):", lora.base_linear.weight.grad is None)
    print("  A.grad is not None:", lora.A.grad is not None)
    print("  B.grad is not None:", lora.B.grad is not None)

    # ---- Test 3: manually compute expected output, compare to LoRALinear ----
    with torch.no_grad():
        # perturb B away from zero manually to test the actual add-on math
        lora.B.copy_(torch.randn(2, 8) * 0.1)
        expected = base(x) + (x @ lora.A @ lora.B) * lora.scaling
        actual = lora(x)
    print("\nTest 3: manual computation matches forward() after perturbing B")
    print("  max diff:", (expected - actual).abs().max().item())
    print("  allclose:", torch.allclose(expected, actual, atol=1e-6))

    # ---- Test 4: parameter count comparison ----
    full_finetune_params = base.weight.numel()
    lora_trainable_params = lora.A.numel() + lora.B.numel()
    print(f"\nTest 4: parameter comparison for this one 8x8 layer")
    print(f"  full fine-tune would train: {full_finetune_params} params")
    print(f"  LoRA (r=2) trains:          {lora_trainable_params} params")
    print(f"  reduction: {full_finetune_params/lora_trainable_params:.1f}x fewer trainable params")
