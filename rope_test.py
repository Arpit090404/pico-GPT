import torch
from rope import precompute_rope_freqs, apply_rope

torch.manual_seed(42)

head_dim = 8
max_len = 64

cos, sin = precompute_rope_freqs(head_dim, max_len)

# Create ONE query vector and ONE key vector
q = torch.randn(1, 1, 1, head_dim)
k = torch.randn(1, 1, 1, head_dim)

def rope_at_position(x, pos):
    return apply_rope(
        x,
        cos[pos:pos+1],
        sin[pos:pos+1]
    )

# Same relative distance = 5
q1 = rope_at_position(q, 5)
k1 = rope_at_position(k, 10)

q2 = rope_at_position(q, 20)
k2 = rope_at_position(k, 25)

score1 = torch.sum(q1 * k1)
score2 = torch.sum(q2 * k2)

print("Score 1:", score1.item())
print("Score 2:", score2.item())
print("Difference:", abs(score1 - score2).item())