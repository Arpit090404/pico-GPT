import torch


def precompute_rope_freqs(head_dim, max_len, theta_base=10000.0):
    assert head_dim % 2 == 0

    inv_freq = 1.0 / (
        theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    )

    positions = torch.arange(max_len).float()

    angles = torch.outer(positions, inv_freq)

    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """
    x : (B,H,T,D)

    cos,sin : (T,D/2)
    """

    B, H, T, D = x.shape

    # (B,H,T,D/2,2)
    x = x.reshape(B, H, T, D // 2, 2)

    x1 = x[..., 0]
    x2 = x[..., 1]

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    out = torch.stack((out1, out2), dim=-1)

    return out.flatten(start_dim=-2)