"""
Week 2, Step 2: The full GPT model.

Assembles: token embedding + positional encoding -> N stacked transformer
blocks -> final LayerNorm -> output head (projection to vocab logits).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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

    def forward(self, x, mask=None):
        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        return self.W_o(self.combine_heads(attn_output)), attn_weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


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

    def forward(self, x, mask=None):
        attn_out, attn_weights = self.attn(self.norm1(x), mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, attn_weights


def causal_mask(seq_len, device):
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


class GPT(nn.Module):
    """
    The full model. This is deliberately close to nanoGPT's structure so
    what you learn here transfers directly to reading Karpathy's code.
    """
    def __init__(self, vocab_size, d_model=128, num_heads=4, d_ff=512,
                 num_layers=4, max_len=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Token embedding: lookup table, ID -> d_model-dim vector.
        # This IS a learned parameter (unlike positional encoding).
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # Output head: projects from d_model back UP to vocab_size, giving
        # one logit per possible next token.
        self.output_head = nn.Linear(d_model, vocab_size, bias=False)

        # WEIGHT TYING: reuse the token embedding matrix as the output
        # head's weight matrix. Intuition: "the vector that represents
        # token X as input" and "the vector we compare against to decide
        # if the output IS token X" can be the same learned vector -- this
        # cuts parameters significantly (embedding tables are often huge)
        # and empirically tends to improve performance slightly.
        self.output_head.weight = self.token_embedding.weight

    def forward(self, idx):
        """idx: (batch, seq_len) of token IDs (integers)."""
        batch_size, seq_len = idx.shape
        assert seq_len <= self.max_len, "sequence longer than max_len"

        x = self.token_embedding(idx)      # (batch, seq_len, d_model)
        x = self.pos_encoding(x)           # add positional info
        x = self.dropout(x)

        mask = causal_mask(seq_len, idx.device)

        attn_weights_all = []
        for block in self.blocks:
            x, attn_weights = block(x, mask)
            attn_weights_all.append(attn_weights)

        x = self.final_norm(x)
        logits = self.output_head(x)       # (batch, seq_len, vocab_size)
        return logits, attn_weights_all

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """
        Autoregressive generation with optional top-k / top-p filtering.

        top_k: if set, only the k highest-probability tokens are considered
               at each step -- everything else gets zero probability.
        top_p: if set, keep the SMALLEST set of top tokens whose cumulative
               probability exceeds p (nucleus sampling). Adapts to model
               confidence automatically, unlike a fixed top_k.

        Both can be combined: top_k narrows the candidate pool first, then
        top_p further trims it based on cumulative probability.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature   # (batch, vocab_size)

            if top_k is not None:
                # torch.topk gives the k largest values; anything OUTSIDE
                # that set gets logit = -inf, so softmax makes it exactly 0.
                k = min(top_k, logits.size(-1))
                top_k_values, _ = torch.topk(logits, k, dim=-1)
                # the k-th largest value in each row is the cutoff threshold
                threshold = top_k_values[:, [-1]]     # (batch, 1)
                logits = torch.where(logits < threshold,
                                      torch.full_like(logits, float('-inf')),
                                      logits)

            if top_p is not None:
                # Sort descending, take cumulative sum of probabilities,
                # find where it first exceeds top_p -- everything AFTER
                # that point gets removed.
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Shift right by one: we want to KEEP the token that pushes
                # cumulative probability just over top_p (that's the token
                # that completes the nucleus), only remove tokens AFTER it.
                sorted_remove = cumulative_probs > top_p
                sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
                sorted_remove[:, 0] = False  # always keep at least the top token

                # Map the "remove" mask back from sorted order to original
                # vocabulary order using scatter.
                remove_mask = torch.zeros_like(logits, dtype=torch.bool)
                remove_mask.scatter_(-1, sorted_idx, sorted_remove)
                logits = logits.masked_fill(remove_mask, float('-inf'))

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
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
    logits, attn_weights_all = model(idx)

    print("Input shape (token IDs): ", idx.shape)     # (2, 10)
    print("Output logits shape:     ", logits.shape)  # (2, 10, 30) -- one score per vocab entry, per position
    print("Number of attn weight sets (== num_layers):", len(attn_weights_all))

    # Confirm weight tying actually shares memory, not just equal values
    print("\nWeight tying check (same tensor object):",
          model.output_head.weight is model.token_embedding.weight)

    # Try generation with an untrained model -- expect gibberish, but the
    # MECHANICS (shape growing by 1 each step) should work correctly.
    prompt = torch.zeros((1, 1), dtype=torch.long)  # start with token 0
    generated = model.generate(prompt, max_new_tokens=15)
    print("\nGenerated token IDs (untrained, so gibberish is expected):")
    print(generated[0].tolist())