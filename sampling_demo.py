"""Educational demo for temperature and top-k sampling.

This file is not required to train the toy LLM.  It is kept separate so the core
project stays clean while still preserving the useful sampling explanation from
the notebook-style code. It uses a fixed miniature vocabulary to show how
logits, probability distributions, and sampling choices relate to each other
without needing to load or train a language model.
"""

import torch


# A tiny toy vocabulary so the sampling behavior is easy to inspect by eye.
vocab = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8,
}

# Reverse mapping from token ID back to token string.
inverse_vocab = {v: k for k, v in vocab.items()}

# Pretend these are the model's raw next-token scores for the toy vocabulary.
# Larger logits become larger probabilities after softmax.
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)


# Convert logits into probabilities after applying a temperature value. This
# demonstrates how temperature changes the sharpness of a sampling distribution.
def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply temperature scaling, then softmax.

    Lower temperature makes the distribution sharper.  Higher temperature makes
    the distribution flatter and more random.
    """

    if temperature <= 0:
        raise ValueError("temperature must be greater than 0 for this demo")

    return torch.softmax(logits / temperature, dim=0)


# Draw repeated samples from a probability distribution and show token counts.
# This makes randomness visible by summarizing many individual draws.
def print_sampled_tokens(probas: torch.Tensor) -> None:
    """Sample 1,000 tokens and print how often each token appears."""

    torch.manual_seed(123)

    # Draw 1,000 samples from the categorical distribution.
    sample = [torch.multinomial(probas, num_samples=1).item() for _ in range(1_000)]

    # Count how often each token ID appeared.
    sampled_ids = torch.bincount(torch.tensor(sample), minlength=len(probas))

    # Print counts in vocabulary order.
    for token_id, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[token_id]}")


# Run the toy sampling examples for greedy decoding, temperature, and top-k. This
# file is educational and is not required for training the GPT model.
def main() -> None:
    """Run the sampling demonstrations."""

    # Standard softmax converts logits to probabilities.
    probas = torch.softmax(next_token_logits, dim=0)

    # Greedy decoding picks the highest-probability token.
    print("Greedy token:", inverse_vocab[torch.argmax(probas).item()])

    # Multinomial sampling draws one token according to the probability distribution.
    torch.manual_seed(123)
    sampled_id = torch.multinomial(probas, num_samples=1).item()
    print("Sampled token:", inverse_vocab[sampled_id])

    # Compare how often tokens are sampled at different temperatures.
    print("\nSampling 1,000 times at temperature 1.0:")
    print_sampled_tokens(probas)

    print("\nSampling 1,000 times at temperature 0.1:")
    print_sampled_tokens(softmax_with_temperature(next_token_logits, 0.1))

    print("\nSampling 1,000 times at temperature 5.0:")
    print_sampled_tokens(softmax_with_temperature(next_token_logits, 5.0))

    # Demonstrate top-k filtering with k=3.
    top_k = 3
    top_logits, top_pos = torch.topk(next_token_logits, top_k)

    # The third-largest logit is the cutoff.  Anything below it is removed.
    min_val = top_logits[-1]

    # Replace non-top-k logits with -inf.  Softmax turns those into probability 0.
    filtered_logits = torch.where(
        next_token_logits < min_val,
        torch.tensor(float("-inf")),
        next_token_logits,
    )
    # Normalize over the surviving candidates; masked tokens receive zero
    # probability.
    topk_probas = torch.softmax(filtered_logits, dim=0)

    print("\nTop logits:", top_logits)
    print("Top positions:", top_pos)
    print("Top-k probabilities:", topk_probas)


if __name__ == "__main__":
    main()
