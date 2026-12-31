"""Command-line entry point for text generation with the custom GPT model.

This script restores model weights and architecture from a saved training
checkpoint, converts a text prompt to token IDs and calls the autoregressive
decoder. It does not train or modify the model. Its output is the decoded
prompt followed by the newly generated text.

Example:
    python generate_from_checkpoint.py --prompt "Every effort moves you" \
        --max-new-tokens 50 --temperature 1.0 --top-k 25

This script works with checkpoints trained from:
1. scratch
2. OpenAI GPT-2 fine-tuning
3. resumed checkpoints
"""

# The command-line parser exposes inference settings without editing the model
# code.
import argparse
from pathlib import Path

import tiktoken
import torch

# Import the same tokenizer helpers and checkpoint reconstruction logic used
# during training.
from config import CHECKPOINT_PATH
from generation import generate, text_to_token_ids, token_ids_to_text
from model import GPTModel
from train import get_device, restore_model


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> GPTModel:
    """Load a checkpoint, rebuild the correct model architecture, and load weights."""

    # Reconstruct the architecture from checkpoint metadata and load its
    # parameters on the selected device.
    model = restore_model(checkpoint_path, device)
    # Switch the restored model to inference mode so dropout is disabled.
    model.eval()
    return model


def main() -> None:
    """Parse command-line options, load checkpoint, and print generated text."""

    # Define arguments for selecting a checkpoint, prompt, decoding method and
    # reproducibility.
    parser = argparse.ArgumentParser(description="Generate text with the toy GPT model.")

    # The default points to the checkpoint produced by the standard training
    # command.
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=str(CHECKPOINT_PATH),
        help="Path to the saved model checkpoint.",
    )

    # The prompt provides the initial context, which will grow as new tokens
    # are appended.
    parser.add_argument(
        "--prompt",
        type=str,
        default="Every effort moves you",
        help="Prompt text used to start generation.",
    )

    # Bound the number of generated tokens; this does not include the prompt.
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of tokens to generate after the prompt.",
    )

    # Zero temperature chooses the largest logit deterministically; positive
    # values enable sampling.
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="0.0 uses greedy decoding; higher values increase randomness.",
    )

    # Restrict stochastic sampling to a subset of the highest-scoring
    # vocabulary tokens.
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Only sample from the top-k most likely next tokens.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed for reproducible sampling.",
    )

    args = parser.parse_args()

    # Initialize the random number generator for repeatable sampling in the
    # same environment.
    torch.manual_seed(args.seed)

    # Use the GPT-2 tokenizer so token IDs match the trained embedding and
    # output tables.
    tokenizer = tiktoken.get_encoding("gpt2")
    device = get_device()
    print(f"Using {device} device.")

    # Resolve the requested checkpoint and restore the saved model before
    # inference.
    checkpoint_path = Path(args.checkpoint_path)

    model = load_model_from_checkpoint(checkpoint_path, device)

    # Use the actual model context length.
    context_size = model.pos_emb.weight.shape[0]

    # The generator repeatedly calls the model forward pass, selects a token
    # and appends it to the sequence.
    token_ids = generate(
        model=model,
        idx=text_to_token_ids(args.prompt, tokenizer, device=device),
        max_new_tokens=args.max_new_tokens,
        context_size=context_size,
        temperature=args.temperature,
        top_k=args.top_k,
        # GPT-2 reserves token ID 50256 for the end-of-text marker.
        eos_id=50256,
    )

    # Convert the entire sequence, including the original prompt, back into a
    # readable string.
    print(token_ids_to_text(token_ids, tokenizer))


# Run the CLI only when executed directly, not when imported by a test or
# another module.
if __name__ == "__main__":
    main()
