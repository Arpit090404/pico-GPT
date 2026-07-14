import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding module.

    Precomputes cos/sin caches, supports automatic cache growth beyond
    the initial max_len, and applies rotation to Q/K with an optional
    start_pos offset (needed for KV-cache generation).
    """

    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.max_len_cached = 0  # forces initial cache build

        # cos/sin buffers — populated by _build_cache()
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)

        self._build_cache(max_len, device="cpu", dtype=torch.float32)

    def _build_cache(self, seq_len: int, device, dtype):
        """(Re)builds cos/sin cache up to seq_len, on the given device/dtype."""
        # theta_i = base^(-2i/d), i = 0 .. d/2 - 1
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
        )

        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim/2)

        self.cos_cached = freqs.cos().to(dtype)
        self.sin_cached = freqs.sin().to(dtype)
        self.max_len_cached = seq_len

    def _maybe_extend(self, required_len: int, device, dtype):
        """Grows the cache if a longer sequence is requested."""
        if required_len > self.max_len_cached or self.cos_cached.device != device:
            new_len = max(required_len, self.max_len_cached * 2)
            self._build_cache(new_len, device=device, dtype=dtype)

    def apply(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0):
        """
        q, k: (B, H, T, head_dim)
        start_pos: offset into the sequence (needed for KV-cache decoding,
                   where T=1 but the true position is start_pos + 0)
        """
        B, H, T, D = q.shape
        required_len = start_pos + T
        self._maybe_extend(required_len, device=q.device, dtype=q.dtype)

        cos = self.cos_cached[start_pos:start_pos + T]  # (T, D/2)
        sin = self.sin_cached[start_pos:start_pos + T]

        q_rot = self._rotate(q, cos, sin)
        k_rot = self._rotate(k, cos, sin)
        return q_rot, k_rot

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, H, T, D = x.shape
        x = x.reshape(B, H, T, D // 2, 2)

        x1 = x[..., 0]
        x2 = x[..., 1]

        cos = cos.view(1, 1, T, D // 2)
        sin = sin.view(1, 1, T, D // 2)

        rotated = torch.stack(
            [x1 * cos - x2 * sin,
             x1 * sin + x2 * cos],
            dim=-1,
        )
        return rotated.flatten(-2)