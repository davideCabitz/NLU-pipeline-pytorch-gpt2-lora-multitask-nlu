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

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        """Create the query, key, value and output projections.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads; must divide d_model.
            dropout: Not used in the baseline (step 2 of the spec adds the dropout layers).

        Raises:
            AssertionError: If n_heads does not divide d_model.
        """
        super().__init__()
        assert d_model % n_heads == 0          # every head gets the same number of dimensions
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads        # dimensions per head

        self.w_q = nn.Linear(d_model, d_model)  # q, k, v for all heads at once; split in forward
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)  # concatenated heads back to d_model

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply causal self-attention.

        Args:
            x: Token vectors, shape (B, L, d_model).
            mask: Causal mask, shape (1, 1, L, L); 0 marks a later position, which must stay hidden.

        Returns:
            The new token vectors, shape (B, L, d_model).
        """
        B, L, d_model = x.size()  # batch size, sequence length, d_model

        q = self.w_q(x)  # (B, L, d_model)
        k = self.w_k(x)  # (B, L, d_model)
        v = self.w_v(x)  # (B, L, d_model)

        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)  # n_heads chunks of h_dim: (B, n_heads, L, h_dim)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        # (B, n_heads, L, h_dim) @ (B, n_heads, h_dim, L) -> (B, n_heads, L, L): one score per pair, per head
        similarity = q @ k.transpose(-2, -1)
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim)))  # so scores don't grow with h_dim
        similarity = similarity.masked_fill(mask == 0, float('-inf'))  # later positions: softmax weight exactly 0
        attn = F.softmax(similarity, dim=-1)  # per position: weights over the positions it can see

        y = attn @ v  # (B, n_heads, L, L) @ (B, n_heads, L, h_dim) -> (B, n_heads, L, h_dim)
        y = y.transpose(1, 2)  # (B, L, n_heads, h_dim)
        y = y.contiguous().view(B, L, d_model)  # concatenate the heads; view() needs contiguous memory
        y = self.out_proj(y)

        return y


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear, applied to every token on its own."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        """Create the two linear layers.

        Args:
            d_model: Size of the token vectors.
            hidden_dim: Size of the hidden layer (ff_dim).
            dropout: Not used in the baseline (step 2 of the spec adds the dropout layers).
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to every token independently.

        Args:
            x: Token vectors, shape (B, L, d_model).

        Returns:
            The new token vectors, same shape.
        """
        return self.net(x)


class TransformerBlock(nn.Module):
    """One GPT-2 block (pre-LayerNorm): x + attention(LN(x)), then x + feed_forward(LN(x)).

    The two `x + ...` are the residual connections.
    """

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        """Create the block's two LayerNorms, attention and feed-forward network.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads.
            ff_dim: Hidden size of the feed-forward network.
            dropout: Passed on; not used in the baseline.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: Token vectors, shape (B, L, d_model).
            mask: Causal mask, shape (1, 1, L, L).

        Returns:
            The new token vectors, same shape.
        """
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class GPT2(nn.Module):
    """GPT-2 language model: token + positional embeddings, num_layers blocks, final LayerNorm, output layer."""

    def __init__(
        self,
        vocab_size: int,
        pos_emb_size: int = 1024,
        d_model: int = 768,
        n_heads: int = 12,
        num_layers: int = 12,
        ff_dim: int = 3072,
        dropout: float = 0.1,
    ) -> None:
        """Create the layers and the causal mask.

        The defaults are GPT-2's; the baseline overrides them with much smaller values.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            pos_emb_size: Longest sequence the model can read (one learned vector per position).
            d_model: Size of the token vectors.
            n_heads: Attention heads per block.
            num_layers: Number of Transformer blocks.
            ff_dim: Hidden size of each feed-forward network.
            dropout: Passed on; not used in the baseline.
        """
        super().__init__()
        self.pos_emb_size = pos_emb_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)  # learned, as in GPT-2 (not sinusoidal)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)  # output layer; not tied to token_embed yet

        # lower-triangular: (sub)token i can attend only to (sub)tokens j, 0 <= j <= i
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)  # not learned, but moves with the model on .to(device)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Score every vocabulary token as the *next* token, at every position.

        Args:
            idx: Token ids, shape (B, L).

        Returns:
            Logits, shape (B, L, vocab_size).

        Raises:
            AssertionError: If L > pos_emb_size.
        """
        B, L = idx.shape  # batch size, sequence length
        assert L <= self.pos_emb_size  # no positional embedding was learned beyond pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)  # (B, L, d_model): the (L, d_model) positions broadcast over B

        mask = self.mask[:, :, :L, :L]  # (1, 1, L, L), broadcast over the batch and the heads

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits  # (B, L, vocab)
