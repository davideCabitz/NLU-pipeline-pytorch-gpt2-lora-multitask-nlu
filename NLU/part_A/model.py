"""GPT-2 from scratch for joint intent classification and slot filling (Part 2.A), from lab 05.

The model is lab 05's (05_intent_and_slot_filling.ipynb): on top of the final LayerNorm, slot_out labels
every token and intent_out classifies the utterance from the cls token at its end. The spec's step 2 is
out_dropout, one dropout layer before both output layers; with out_dropout = 0 no layer is created, which
is exactly the lab baseline. The lab's unused `dropout` arguments of the inner layers are left out: the
spec adds dropout only before the output layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        """Initialize the attention layer.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads; must divide d_model.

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

        y = attn @ v  # (B, n_heads, L, h_dim)
        y = y.transpose(1, 2)  # (B, L, n_heads, h_dim)
        y = y.contiguous().view(B, L, d_model)  # concatenate the heads; view needs contiguous memory after transpose
        y = self.out_proj(y)

        return y


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        """Initialize the network.

        Args:
            d_model: Size of the token vectors.
            hidden_dim: Size of the hidden layer (ff_dim).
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
    """One GPT-2 block (pre-LayerNorm): x + attention(LN(x)), then x + feed_forward(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int) -> None:
        """Initialize the block.

        Args:
            d_model: Size of the token vectors.
            n_heads: Number of attention heads.
            ff_dim: Hidden size of the feed-forward network.
        """
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_dim)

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
    """GPT-2 for intent and slots: embeddings, num_layers blocks, final LayerNorm, two output layers."""

    def __init__(
        self,
        vocab_size: int,
        slots_size: int,
        n_intents: int,
        pos_emb_size: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        ff_dim: int,
        out_dropout: float,
    ) -> None:
        """Initialize the model and its causal mask.

        Args:
            vocab_size: Number of words in the vocabulary (pad, unk and cls included).
            slots_size: Number of slot classes (pad included; cls shares the pad id).
            n_intents: Number of intents.
            pos_emb_size: Longest sequence the model can read (one learned vector per position).
            d_model: Size of the token vectors.
            n_heads: Attention heads per block.
            num_layers: Number of Transformer blocks.
            ff_dim: Hidden size of each feed-forward network.
            out_dropout: Dropout probability before the output layers (spec step 2); 0 means no dropout layer.
        """
        super().__init__()
        self.pos_emb_size = pos_emb_size

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(pos_emb_size, d_model)  # learned, as in GPT-2 (not sinusoidal)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        # one dropout layer shared by both output layers; at 0, nn.Identity: no layer, as in the lab baseline
        self.out_dropout = nn.Dropout(out_dropout) if out_dropout > 0 else nn.Identity()
        self.slot_out = nn.Linear(d_model, slots_size)
        self.intent_out = nn.Linear(d_model, n_intents)

        # lower-triangular: position i attends only to positions j <= i
        mask = torch.tril(torch.ones(pos_emb_size, pos_emb_size)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)  # not learned, but moves with the model on .to(device)

    def forward(self, idx: torch.Tensor, seq_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every slot label at every position, and every intent for each utterance.

        Args:
            idx: Token ids, shape (B, L); every utterance ends with cls, then right padding.
            seq_lens: Tokens per utterance, cls included, shape (B,); cls sits at seq_lens - 1.

        Returns:
            (slot logits (B, L, slots_size), intent logits (B, n_intents)).

        Raises:
            AssertionError: If L > pos_emb_size.
        """
        B, L = idx.shape
        assert L <= self.pos_emb_size  # no positional embedding was learned beyond pos_emb_size

        pos = torch.arange(L, device=idx.device)
        x = self.token_embed(idx) + self.pos_embed(pos)  # (B, L, d_model); the positions broadcast over B

        mask = self.mask[:, :, :L, :L]  # (1, 1, L, L), broadcast over the batch and the heads

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        x = self.out_dropout(x)
        slots = self.slot_out(x)  # the cls position also gets slot scores; its label is pad, so the loss skips it

        # The cls vector of each utterance: row i, position seq_lens[i] - 1 (the lab's loop, vectorised).
        cls_vectors = x[torch.arange(B, device=x.device), seq_lens - 1]  # (B, d_model)
        intent = self.intent_out(cls_vectors)

        return slots, intent
