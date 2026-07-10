"""
model.py -- with KV-caching added to generation.

CHANGES vs the original:
  - MultiHeadAttention.forward accepts optional past_kv (cached K,V from
    previous steps) and use_cache. When past_kv is given, newly computed
    K,V are concatenated onto it before attention, and the (possibly
    growing) K,V are returned so the next step can reuse them.
  - PositionalEncoding.forward accepts start_pos, since a token being
    processed via the cache is NOT at position 0 -- it's at whatever
    position the cache has already accumulated.
  - causal_mask generalized to build a RECTANGULAR (s_new x s_total) mask
    instead of assuming queries and keys are the same set of positions.
    Reduces to the original square lower-triangular mask when s_new==s_total
    and start_pos==0 (i.e. the no-cache / training path is unchanged).
  - GPT.forward accepts past_kv_list/use_cache and returns an updated
    past_kv_list. Backward compatible: called with no cache args, behaves
    exactly as before (verified numerically, see kv_cache notes).
  - generate() now uses the cache by default: prefill the prompt once,
    then each subsequent step feeds ONLY the single new token. Falls back
    to the original sliding-window (no-cache) path automatically if
    prompt_len + max_new_tokens would exceed max_len, since the fixed-size
    sinusoidal position table has no room for a token beyond max_len and
    naive KV-cache eviction is a separate, harder problem not solved here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from rope import precompute_rope_freqs, apply_rope


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    return attn_weights @ V, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        b, s, d = x.shape
        return x.view(b, s, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x):
        b, h, s, dk = x.shape
        return x.transpose(1, 2).contiguous().view(b, s, self.d_model)

    def forward(self,x,rope_cos,rope_sin,start_pos,mask=None,past_kv=None,use_cache=False):
        # Q always comes from ONLY the new tokens in x (could be the full
        # prompt during prefill, or a single token during incremental decode).
        Q = self.split_heads(self.W_q(x))   # (b, h, s_new, d_k)
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        seq_len = Q.size(2)

        cos = rope_cos[start_pos:start_pos + seq_len]
        sin = rope_sin[start_pos:start_pos + seq_len]

        Q = apply_rope(Q, cos, sin)
        K = apply_rope(K, cos, sin)
        if past_kv is not None:
            past_K, past_V = past_kv
            # concat along the sequence dimension -- this IS the cache reuse:
            # past_K/past_V were computed on earlier steps and never
            # recomputed here, only the new token's K,V get appended.
            K = torch.cat([past_K, K], dim=2)   # (b, h, s_total, d_k)
            V = torch.cat([past_V, V], dim=2)

        present_kv = (K, V) if use_cache else None

        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        return self.W_o(self.combine_heads(attn_output)), attn_weights, present_kv


'''class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x, start_pos=0):
        seq_len = x.size(1)
        return x + self.pe[:, start_pos:start_pos + seq_len, :]
'''


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.linear2(self.activation(self.linear1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ff = PositionwiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,rope_cos,rope_sin,start_pos,mask=None,past_kv=None,use_cache=False):
        attn_out, attn_weights, present_kv = self.attn(self.norm1(x),rope_cos,rope_sin,start_pos,mask,past_kv,use_cache)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, attn_weights, present_kv


def causal_mask(s_new, s_total, start_pos, device):
    """
    Rectangular causal mask: s_new query positions (absolute positions
    start_pos .. start_pos+s_new-1) attending over s_total key positions
    (absolute positions 0 .. s_total-1).

    Reduces to the original square lower-triangular mask when start_pos=0
    and s_new==s_total (the no-cache path, e.g. training).

    When s_new=1 (incremental decode step), every key position is <= the
    query's absolute position by construction (the cache only ever holds
    PAST tokens plus the current one), so the mask is all-ones -- no
    actual masking needed, but we still build it for a uniform code path.
    """
    query_pos = torch.arange(s_new, device=device).unsqueeze(1) + start_pos  # (s_new, 1)
    key_pos = torch.arange(s_total, device=device).unsqueeze(0)              # (1, s_total)
    mask = (key_pos <= query_pos).float()
    return mask.unsqueeze(0).unsqueeze(0)   # (1, 1, s_new, s_total)


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4, d_ff=512,
                 num_layers=4, max_len=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        head_dim = d_model // num_heads

        cos, sin = precompute_rope_freqs(
            head_dim=head_dim,
            max_len=max_len,
)

        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)
        self.output_head.weight = self.token_embedding.weight

    def forward(self, idx, past_kv_list=None, use_cache=False):
        """
        idx: (batch, seq_len) token IDs.

        If past_kv_list is provided, idx should contain ONLY the NEW
        tokens not yet seen by the cache (seq_len==1 for normal incremental
        decoding, or more during a "prefill several new tokens at once"
        case). start_pos is inferred from how much the cache already holds.

        Returns (logits, attn_weights_all, new_past_kv_list). When
        use_cache=False, new_past_kv_list is None and everything else is
        IDENTICAL to the original implementation (verified numerically).
        """
        batch_size, seq_len = idx.shape
        start_pos = past_kv_list[0][0].size(2) if past_kv_list is not None else 0
        total_len = start_pos + seq_len
        assert total_len <= self.rope_cos.size(0), "sequence exceeds precomputed RoPE length"

        x = self.token_embedding(idx)
        x = self.dropout(x)

        mask = causal_mask(seq_len, total_len, start_pos, idx.device)

        new_past_kv_list = [] if use_cache else None
        attn_weights_all = []
        for i, block in enumerate(self.blocks):
            past_kv = past_kv_list[i] if past_kv_list is not None else None
            x, attn_weights, present_kv = block(x, self.rope_cos, self.rope_sin, start_pos, mask, past_kv, use_cache)
            attn_weights_all.append(attn_weights)
            if use_cache:
                new_past_kv_list.append(present_kv)

        x = self.final_norm(x)
        logits = self.output_head(x)
        return logits, attn_weights_all, new_past_kv_list

    def _sample_next(self, logits, temperature, top_k, top_p):
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            k = min(top_k, logits.size(-1))
            top_k_values, _ = torch.topk(logits, k, dim=-1)
            threshold = top_k_values[:, [-1]]
            logits = torch.where(logits < threshold,
                                  torch.full_like(logits, float('-inf')),
                                  logits)

        if top_p is not None:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_remove = cumulative_probs > top_p
            sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
            sorted_remove[:, 0] = False
            remove_mask = torch.zeros_like(logits, dtype=torch.bool)
            remove_mask.scatter_(-1, sorted_idx, sorted_remove)
            logits = logits.masked_fill(remove_mask, float('-inf'))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 use_cache=True):
        self.eval()
        prompt_len = idx.size(1)

        # Fixed-size sinusoidal position table has no room past max_len, and
        # naive caching can't slide the window without evicting cache entries
        # (harder problem, not solved here) -- fall back to the original
        # sliding-window behavior if the request would exceed max_len.
        if use_cache and prompt_len + max_new_tokens > self.max_len:
            print(f"[generate] prompt_len({prompt_len}) + max_new_tokens({max_new_tokens}) "
                  f"= {prompt_len + max_new_tokens} exceeds max_len({self.max_len}); "
                  f"KV-cache doesn't support eviction, falling back to no-cache "
                  f"sliding-window generation.")
            use_cache = False

        if not use_cache:
            # ---- original implementation, unchanged ----
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.max_len:]
                logits, _, _ = self.forward(idx_cond)
                next_id = self._sample_next(logits, temperature, top_k, top_p)
                idx = torch.cat([idx, next_id], dim=1)
            return idx

        # ---- cached path ----
        # Prefill: process the whole prompt ONCE, building the cache for
        # every position in it.
        logits, _, past_kv_list = self.forward(idx, use_cache=True)
        next_id = self._sample_next(logits, temperature, top_k, top_p)
        idx = torch.cat([idx, next_id], dim=1)

        # Each subsequent step: feed ONLY the single new token. Its K,V get
        # computed once and appended to the cache; all earlier K,V are
        # reused, not recomputed.
        for _ in range(max_new_tokens - 1):
            logits, _, past_kv_list = self.forward(next_id, past_kv_list=past_kv_list,
                                                     use_cache=True)
            next_id = self._sample_next(logits, temperature, top_k, top_p)
            idx = torch.cat([idx, next_id], dim=1)

        return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    vocab_size = 30
    model = GPT(vocab_size, d_model=64, num_heads=4, d_ff=256, num_layers=3, max_len=64)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")

    batch_size, seq_len = 2, 10
    idx = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, attn_weights_all, _ = model(idx)

    print("Input shape (token IDs): ", idx.shape)
    print("Output logits shape:     ", logits.shape)
    print("Number of attn weight sets (== num_layers):", len(attn_weights_all))

    print("\nWeight tying check (same tensor object):",
          model.output_head.weight is model.token_embedding.weight)

    prompt = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=15)
    print("\nGenerated token IDs (untrained, so gibberish is expected):")
    print(generated[0].tolist())