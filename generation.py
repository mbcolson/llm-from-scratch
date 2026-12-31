"""Token conversion and text generation helpers.

This file contains both simple greedy decoding and more flexible sampling with
optional temperature and top-k filtering. Training uses these helpers to show
progress samples, while checkpoint inference uses them to produce continuations.
The model supplies logits; this module controls how the next token is selected.
"""

from typing import Optional
import math

import torch


# Convert a prompt string into the batched tensor format expected by GPTModel.
# This helper keeps tokenization and device placement consistent across scripts.
def text_to_token_ids(
    text: str,
    tokenizer,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert a text prompt into a [1, num_tokens] tensor of token IDs."""

    # tiktoken returns a Python list of integers.
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

    # Add a batch dimension because the model always expects batched input.
    token_ids = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    # Move to the model's device if one was provided.
    if device is not None:
        token_ids = token_ids.to(device)

    return token_ids


# Convert generated token IDs back into readable text. This removes the batch
# dimension and decodes with the same tokenizer used for encoding.
def token_ids_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    """Convert token IDs back into a text string."""

    # Remove a single batch dimension and bring the tensor to CPU for decoding.
    flat = token_ids.squeeze(0).detach().cpu()
    return tokenizer.decode(flat.tolist())


# Generate tokens with deterministic greedy decoding. This is useful for quick
# debugging because the same model and prompt always produce the same output.
@torch.no_grad()
def generate_text_simple(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.Tensor:
    """Greedy decoding: always choose the token with the largest logit.

    Greedy decoding is deterministic and useful for debugging, but it can be
    repetitive.  Use `generate()` below for temperature and top-k sampling.
    """

    # Delegate to the same autoregressive implementation so the two entry
    # points behave consistently.
    return generate(model, idx, max_new_tokens, context_size, temperature=0.0)


# Generate tokens with optional temperature sampling, top-k filtering, and EOS
# stopping. This is the main generation helper used by training and inference.
@torch.no_grad()
def generate(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Generate new token IDs from a prompt.

    Args:
        model: The GPTModel or another compatible model.
        idx: Prompt token IDs with shape [batch_size, num_prompt_tokens].
        max_new_tokens: Maximum number of tokens to append.
        context_size: Maximum context window supported by the model.
        temperature: 0.0 means greedy decoding.  Higher values increase
            randomness.  Common values are around 0.7-1.2.
        top_k: If provided, only the k highest-logit tokens can be sampled.
        eos_id: Optional end-of-sequence token ID.  Rows that generate this token
            are marked finished.

    Important fixes compared with the notebook version:
        - top-k filtering selects exactly k candidate indices for each batch row.
        - eos_id handling tracks finished rows instead of assuming batch size 1.
        - the model's original train/eval mode is restored after generation.
    """

    # Validate generation settings early so mistakes fail with useful messages.
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if context_size <= 0:
        raise ValueError("context_size must be positive")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer or None")

    # Generation needs at least one context token per sequence in order to
    # select a next token.
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
        raise ValueError("idx must contain a non-empty batch of prompt tokens.")
    if eos_id is not None and eos_id < 0:
        raise ValueError("eos_id must be non-negative.")

    # Disable dropout during generation, but remember the previous mode.
    model_was_training = model.training
    model.eval()

    # Use a finally block to restore the original mode even if inference raises
    # an exception.
    try:
        # Track which rows have generated eos_id.  This lets batched generation stop
        # only when every row is finished.
        batch_size = idx.shape[0]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=idx.device)

        for _ in range(max_new_tokens):
            # Use only the latest context_size tokens as model input.
            idx_cond = idx[:, -context_size:]

            # Predict logits for each position, then keep only the final position.
            logits = model(idx_cond)
            logits = logits[:, -1, :]  # [batch_size, vocab_size]

            # Ensure the requested stopping token is a valid vocabulary ID for
            # this model.
            if eos_id is not None and eos_id >= logits.shape[-1]:
                raise ValueError("eos_id must be within the model vocabulary.")

            # Greedy decoding does not need top-k filtering or softmax.
            if temperature == 0.0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                if top_k is not None:
                    # Cap the candidate count by the actual vocabulary size.
                    k = min(top_k, logits.shape[-1])
                    # Select exactly k indices, even when scores tie at the cutoff.
                    logits, candidate_ids = torch.topk(logits, k, dim=-1)
                # Subtract the maximum BEFORE scaling to avoid overflow at low
                # temperatures. Use at least float32 for half-precision models.
                if logits.dtype in (torch.float16, torch.bfloat16):
                    logits = logits.float()
                logits = logits - logits.max(dim=-1, keepdim=True).values
                # Clamp only values too small to represent in this dtype.
                scale = max(temperature, torch.finfo(logits.dtype).tiny)
                # Convert scaled logits to a probability distribution over the
                # remaining candidate tokens.
                probs = torch.softmax(logits / scale, dim=-1)
                # Draw one token index per batch row rather than always taking
                # the most likely token.
                idx_next = torch.multinomial(probs, num_samples=1)
                if top_k is not None:
                    # Map the sampled index within the top-k array back to its
                    # original vocabulary ID.
                    idx_next = candidate_ids.gather(-1, idx_next)

            if eos_id is not None:
                # If a row is already finished, keep appending eos_id rather than
                # letting it continue sampling random tokens.
                eos_tokens = torch.full_like(idx_next, eos_id)
                idx_next = torch.where(finished[:, None], eos_tokens, idx_next)

                # Mark rows that generated eos_id on this step.
                finished = finished | (idx_next.squeeze(1) == eos_id)

            # Append the new token column to the sequence.
            idx = torch.cat((idx, idx_next), dim=1)

            # Stop early once all batch rows have reached eos_id.
            if eos_id is not None and finished.all():
                break

    finally:
        # Restore training mode if the generator was used to inspect progress
        # during training.
        model.train(model_was_training)

    # The output keeps the complete prompt plus all generated tokens.
    return idx
