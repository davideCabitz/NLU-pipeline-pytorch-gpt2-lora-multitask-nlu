"""Model of Part 1.A: a small GPT-2 (decoder-only Transformer) written from scratch in PyTorch.

Taken from lab 04 (04_LM_with_transformers.ipynb); the computation is unchanged. This is the
*baseline* architecture of the spec:
- no dropout layers yet: the `dropout` arguments are accepted but not used (step 2 of the spec);
- no weight tying yet: token_embed and lm_head are two separate matrices (step 3 of the spec).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention: every position mixes the values of itself and of the earlier positions."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0          # every head gets the same number of dimensions
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads        # dimensions per head

        # projections of the input into queries, keys and values (all heads at once)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # projection of the concatenated heads back to d_model
        self.out_proj = nn.Linear(d_model, d_model)
        # `dropout` is not used in the baseline (step 2 of the spec adds the dropout layers)

    def forward(self, x, mask):
        # batch size B, sequence length L, d_model
        B, L, d_model = x.size()

        q = self.w_q(x)  # (B, L, d_model)
        k = self.w_k(x)  # (B, L, d_model)
        v = self.w_v(x)  # (B, L, d_model)

        # split d_model into n_heads chunks of h_dim and reshape to (B, n_heads, L, h_dim)
        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        # dot-product between each head's q and k matrices
        # (B, n_heads, L, h_dim) * (B, n_heads, h_dim, L) -> (B, n_heads, L, L), i.e., similarities for each head
        similarity = q @ k.transpose(-2, -1)  # transpose(-2,-1) transposes the k matrix for each head

        # normalize: divide by sqrt(h_dim) so the scores do not grow with the head size
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim)))

        # mask: where mask == 0 (a later position) the score becomes -inf, so its softmax weight is exactly 0
        similarity = similarity.masked_fill(mask == 0, float('-inf'))

        # attention weights: for every position, a distribution over the positions it can see
        attn = F.softmax(similarity, dim=-1)

        y = attn @ v  # (B, n_heads, L, L) * (B, n_heads, L, h_dim) -> (B, n_heads, L, h_dim)
        y = y.transpose(1, 2)  # (B, L, n_heads, h_dim)
        # concatenate outputs of each head (contiguous is necessary to use view())
        y = y.contiguous().view(B, L, d_model)  # (B, L, d_model)
        y = self.out_proj(y)

        return y


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear, applied to every token on its own."""

    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        # `dropout` is not used in the baseline (step 2 of the spec adds the dropout layers)

    def forward(self, x):
        # applied over each token independently
        return self.net(x)


class TransformerBlock(nn.Module):
    """One GPT-2 block (pre-LayerNorm): x + attention(LN(x)), then x + feed_forward(LN(x))."""

    def __init__(self, d_model, n_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x, mask):
        # layer norm, attention, residual
        x = x + self.attn(self.ln1(x), mask)
        # layer norm, feedforward, residual
        x = x + self.ff(self.ln2(x))
        return x


class GPT2(nn.Module):
    """GPT-2 language model: token + positional embeddings, num_layers blocks, final LayerNorm, output layer.

    forward(idx) takes token ids (B, L) and returns, for every position, the scores (logits) of
    every vocabulary token being the *next* token: shape (B, L, vocab_size).
    """

    def __init__(
        self,
        vocab_size,
        # GPT2 default hyperparameters (the baseline overrides them with much smaller values)
        pos_emb_size=1024,
        d_model=768,
        n_heads=12,
        num_layers=12,
        ff_dim=3072,
        dropout=0.1,
    ):
        super().__init__()
        self.pos_emb_size = pos_emb_size

        # learnable token embeddings
        self.token_embed = nn.Embedding(vocab_size, d_model)
        # learnable positional embeddings
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        # output layer
        self.lm_head = nn.Linear(d_model, vocab_size)

        # triangular matrix: (sub)token i will only be able to attend (sub)tokens j, 0 <= j <= i
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        # mask is not a learnable parameter,
        # but needs to be moved with everything else when doing .to(device)
        self.register_buffer("mask", mask)

    def forward(self, idx):
        B, L = idx.shape  # batch size, sequence length
        # positional embedding at most for position self.pos_emb_size
        # longer sequences cannot be processed (the model never learned positional embeddings for positions greater than self.pos_emb_size)
        assert L <= self.pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)  # (B, L, d_model): the (L, d_model) positions are broadcast over B

        mask = self.mask[:, :, :L, :L]  # (1, 1, L, L), broadcast over the batch and the heads

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits  # (B, L, vocab)
