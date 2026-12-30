"""GPT-2 (decoder-only Transformer) written from scratch for Part 1.A, from lab 04 (04_LM_with_transformers.ipynb).

Changes to the lab's model, as the spec requires:
- step 2: four dropout layers, all with the same rate `dropout`, in the places the spec lists (marked
  "dropout 1 of 4" to "4 of 4" below). With dropout 0 no random numbers are drawn, so the model computes
  exactly the lab baseline;
- step 3: optional weight tying, lm_head uses the very same weight tensor as token_embed. lm_head keeps
  its own bias: the spec ties the weights, and the embedding has no bias to share.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention, with dropout on the attention weights and on the output."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        """Initialize the attention layer.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads; must divide d_model.
            dropout: Rate of the two dropout layers: on the attention weights and after out_proj.

        Raises:
            AssertionError: If n_heads does not divide d_model.
        """
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.h_dim = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)  # all heads at once, split in forward
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)  # dropout 2 of 4: on the attention weights
        self.out_dropout = nn.Dropout(dropout)   # dropout 3 of 4: after the output projection

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply causal self-attention.

        Args:
            x: Token vectors, shape (B, L, d_model).
            mask: Causal mask, shape (1, 1, L, L); 0 marks a later position, which must stay hidden.

        Returns:
            The new token vectors, shape (B, L, d_model).
        """
        B, L, d_model = x.size()

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        q = q.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)  # (B, n_heads, L, h_dim)
        k = k.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.h_dim).transpose(1, 2)

        similarity = q @ k.transpose(-2, -1)  # (B, n_heads, L, L): one score per pair of positions, per head
        similarity = similarity * (1 / torch.sqrt(torch.tensor(self.h_dim)))  # else a large h_dim saturates the softmax
        similarity = similarity.masked_fill(mask == 0, float('-inf'))  # later positions get softmax weight exactly 0
        attn = F.softmax(similarity, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v  # (B, n_heads, L, h_dim)
        y = y.transpose(1, 2)  # (B, L, n_heads, h_dim)
        y = y.contiguous().view(B, L, d_model)  # concatenate the heads; view needs contiguous memory after transpose
        y = self.out_proj(y)
        y = self.out_dropout(y)

        return y


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear -> Dropout."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        """Initialize the network.

        Args:
            d_model: Size of the token vectors.
            hidden_dim: Size of the hidden layer (ff_dim).
            dropout: Rate of the dropout layer after the last linear layer.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            # dropout 4 of 4: after the last linear layer; it has no weights and comes last, so the weight
            # names (net.0, net.2) are unchanged
            nn.Dropout(dropout),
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
    """One GPT-2 block (pre-LayerNorm): x + attention(LN(x)), then x + feed_forward(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        """Initialize the block.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads.
            ff_dim: Hidden size of the feed-forward network.
            dropout: Rate of the block's three dropout layers (two in attention, one in the feed-forward).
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
        weight_tying: bool = False,
    ) -> None:
        """Initialize the model and its causal mask.

        The size defaults are GPT-2 small's; functions.model_kwargs always passes the run's own values.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            pos_emb_size: Longest sequence the model can read (one learned vector per position).
            d_model: Size of the token vectors.
            n_heads: Attention heads per block.
            num_layers: Number of Transformer blocks.
            ff_dim: Hidden size of each feed-forward network.
            dropout: Rate of every dropout layer (1 after the embeddings + 3 per block); 0 turns them all off.
            weight_tying: If True, lm_head.weight is token_embed.weight (one shared tensor).
        """
        super().__init__()
        self.pos_emb_size = pos_emb_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)  # learned, as in GPT-2 (not sinusoidal)
        self.emb_dropout = nn.Dropout(dropout)  # dropout 1 of 4: after summing token and positional embeddings

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        if weight_tying:
            # Step 3. Same shape (vocab_size, d_model): row i is token i's input vector and its output vector.
            # Assigning the Parameter makes both layers use, and update, one tensor; only the bias stays separate.
            self.lm_head.weight = self.token_embed.weight

        # lower-triangular: position i attends only to positions j <= i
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
        _, L = idx.shape
        assert L <= self.pos_emb_size  # no positional embedding was learned beyond pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)  # (B, L, d_model); the positions broadcast over B
        x = self.emb_dropout(x)

        mask = self.mask[:, :, :L, :L]  # (1, 1, L, L), broadcast over the batch and the heads

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits
