"""Core GPT-style model components.

This file contains the neural-network architecture only.  It intentionally does
not download data, train the model, or generate text from prompts.  Keeping the
architecture separate makes it easier to reuse from both `train.py` and
`generate_from_checkpoint.py`.
"""

import math

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization with learnable scale and shift.

    LayerNorm normalizes each token's embedding vector independently.  In a GPT
    block, the input shape is usually [batch_size, num_tokens, emb_dim], and the
    normalization happens across the final `emb_dim` dimension.
    """

    # Initialize the learnable parameters used after normalization. The scale
    # and shift vectors have one value per embedding dimension.
    def __init__(self, emb_dim: int) -> None:
        super().__init__()

        # Small constant added to the variance so division by zero is avoided.
        self.eps = 1e-5

        # Learnable per-dimension scale and shift.  These let the model undo or
        # adjust the normalization if that helps training.
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    # Normalize the incoming hidden states across the embedding dimension. This
    # keeps activations well-scaled before attention or feed-forward layers.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean and variance are computed across the embedding dimension only.
        # keepdim=True preserves shape so broadcasting works in the next lines.
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize to approximately zero mean and unit variance.
        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        # Apply the learnable affine transformation.
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation.

    GPT-style models typically use GELU instead of ReLU in the feed-forward
    network.  This implementation uses the tanh approximation popularized by
    the original GPT/BERT family of models.
    """

    # Apply the GELU nonlinearity elementwise to the input tensor. This gives the
    # feed-forward network a smooth activation function commonly used in GPTs.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use math.sqrt(...) as a Python float constant.  This avoids creating a
        # new torch tensor on every forward pass and is device-safe.
        return 0.5 * x * (
            1.0
            + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    """Position-wise feed-forward network inside a transformer block.

    The feed-forward sublayer expands each token representation to 4x the model
    width, applies GELU, then projects it back to the original width.  It is
    called "position-wise" because it processes each token independently.
    """

    # Build the two-layer MLP used inside each transformer block. The hidden
    # layer expands the embedding width before projecting back down.
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        emb_dim = cfg["emb_dim"]

        self.layers = nn.Sequential(
            # Expand from emb_dim to 4 * emb_dim.
            nn.Linear(emb_dim, 4 * emb_dim),
            # Add nonlinearity.
            GELU(),
            # Project back to emb_dim so the residual connection can be added.
            nn.Linear(4 * emb_dim, emb_dim),
        )

    # Run the position-wise MLP on every token representation. The sequence
    # length and batch size are preserved while the final dimension is transformed.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input and output shapes are both [batch_size, num_tokens, emb_dim].
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention.

    Self-attention lets every token build a context vector from other tokens in
    the same sequence.  The causal mask ensures token i can only attend to token
    positions <= i, which is required for next-token prediction.
    """

    # Initialize projections, output mixing, dropout, and the causal attention mask.
    # The mask is registered once and reused every forward pass.
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()

        # Each head receives an equal slice of the output dimension.
        if num_heads <= 0 or d_out <= 0 or d_out % num_heads != 0:
            raise ValueError("d_out must be divisible by num_heads")

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # Learned projections from input embeddings to queries, keys, and values.
        # Each projection produces vectors for all heads at once; the result is
        # split into heads later in forward().
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Final projection after all attention heads are concatenated.
        self.out_proj = nn.Linear(d_out, d_out)

        # Dropout is applied to attention weights during training.
        self.dropout = nn.Dropout(dropout)

        # Register the causal mask as a buffer rather than a parameter:
        # - It is saved with the model state.
        # - It moves with model.to(device).
        # - It is not updated by the optimizer.
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    # Compute causal multi-head self-attention for a batch of token embeddings.
    # Each token can use previous tokens but is blocked from looking ahead.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, num_tokens, d_in]
        batch_size, num_tokens, _ = x.shape

        # Project the same input into key, query, and value spaces.
        # Each output has shape [batch_size, num_tokens, d_out].
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split d_out into num_heads separate heads.
        # New shape: [batch_size, num_tokens, num_heads, head_dim].
        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim)

        # Move the head dimension before the token dimension so attention is
        # computed independently for each head.
        # New shape: [batch_size, num_heads, num_tokens, head_dim].
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention scores.
        # keys.transpose(2, 3): [batch_size, num_heads, head_dim, num_tokens]
        # attn_scores:          [batch_size, num_heads, num_tokens, num_tokens]
        attn_scores = queries @ keys.transpose(2, 3)

        # Crop the prebuilt mask to the actual sequence length and fill future
        # positions with -inf.  After softmax, those positions become 0.
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(mask_bool, -torch.inf)

        # Divide by sqrt(head_dim) to keep logits numerically well-scaled.
        attn_weights = torch.softmax(attn_scores / math.sqrt(self.head_dim), dim=-1)

        # Randomly drop some attention links during training for regularization.
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of value vectors for each token and head.
        # Result shape: [batch_size, num_heads, num_tokens, head_dim].
        context_vec = attn_weights @ values

        # Move token dimension back before heads, then concatenate all heads.
        # Final shape before out_proj: [batch_size, num_tokens, d_out].
        context_vec = context_vec.transpose(1, 2)
        context_vec = context_vec.contiguous().view(batch_size, num_tokens, self.d_out)

        # Mix information across heads.
        return self.out_proj(context_vec)


class TransformerBlock(nn.Module):
    """One GPT-style transformer block.

    The block uses pre-normalization:
        x -> LayerNorm -> Attention -> Dropout -> Residual Add
        x -> LayerNorm -> FeedForward -> Dropout -> Residual Add
    """

    # Construct the attention, feed-forward, normalization, and dropout sublayers.
    # These pieces form one residual GPT transformer block.
    def __init__(self, cfg: dict) -> None:
        super().__init__()

        # Causal self-attention sublayer.
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],                       # Input embedding size, e.g. 768.
            d_out=cfg["emb_dim"],                      # Output size stays the same so residual connections work.
            context_length=cfg["context_length"],      # Maximum number of tokens the attention mask supports.
            num_heads=cfg["n_heads"],                  # Number of parallel attention heads.
            dropout=cfg["drop_rate"],                  # Dropout rate used inside attention.
            qkv_bias=cfg["qkv_bias"],                  # Whether query/key/value linear layers use bias terms.
        )

        # Position-wise MLP sublayer.
        self.ff = FeedForward(cfg)

        # Separate LayerNorm modules before attention and feed-forward.
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])

        # Dropout is applied to each sublayer's output before adding the shortcut.
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    # Apply one full transformer block to hidden states. The method keeps the
    # tensor shape unchanged so blocks can be stacked repeatedly.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Save the original input so we can add it back after attention.
        shortcut = x
    
        # Normalize before attention, then let tokens attend to earlier tokens.
        x = self.norm1(x)
        x = self.att(x)
    
        # Apply dropout during training, then add the original input back.
        x = self.drop_shortcut(x)
        x = x + shortcut
    
        # Save the updated x so we can add it back after feed-forward.
        shortcut = x
    
        # Normalize before the feed-forward network, then refine each token.
        x = self.norm2(x)
        x = self.ff(x)
    
        # Apply dropout during training, then add the saved input back.
        x = self.drop_shortcut(x)
        x = x + shortcut
    
        return x


class GPTModel(nn.Module):
    """Minimal GPT-style next-token language model."""

    # Assemble the full GPT model from embeddings, transformer blocks, and an output head.
    # The configuration is copied so it can be saved with checkpoints later.
    def __init__(self, cfg: dict) -> None:
        super().__init__()

        # Keep a copy of the config so it can be stored in checkpoints.
        self.cfg = dict(cfg)

        # Token embedding table: maps token IDs to vectors.
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])

        # Positional embedding table: one learned vector for each sequence position.
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])

        # Dropout after token + position embeddings.
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Main transformer stack.
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # Final normalization before the vocabulary projection.
        self.final_norm = LayerNorm(cfg["emb_dim"])

        # Output projection: one logit per vocabulary token at each position.
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        # GPT-2 can share its input embedding and output projection parameter.
        # Both participate in training through the same tensor.
        if cfg.get("tie_weights", False):
            self.out_head.weight = self.tok_emb.weight

    # Convert a batch of token IDs into vocabulary logits for next-token prediction.
    # The output contains one vector of raw vocabulary logits at every position.
    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        # in_idx contains integer token IDs with shape [batch_size, num_tokens].
        _, seq_len = in_idx.shape

        # Give a clear error if the caller provides too much context.
        if seq_len > self.pos_emb.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model context length "
                f"{self.pos_emb.num_embeddings}"
            )

        # Convert token IDs into token embeddings.
        # Shape: [batch_size, num_tokens, emb_dim].
        tok_embeds = self.tok_emb(in_idx)

        # Create position IDs [0, 1, ..., seq_len-1] on the same device as input.
        pos_ids = torch.arange(seq_len, device=in_idx.device)

        # Convert position IDs into positional embeddings.
        # Shape: [num_tokens, emb_dim]; broadcasts over the batch dimension below.
        pos_embeds = self.pos_emb(pos_ids)

        # Combine token identity and token position information.
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)

        # Process through the transformer blocks.
        x = self.trf_blocks(x)

        # Normalize and project to vocabulary logits.
        x = self.final_norm(x)
        logits = self.out_head(x)

        # logits shape: [batch_size, num_tokens, vocab_size].
        return logits
