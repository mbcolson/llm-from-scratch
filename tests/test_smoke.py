"""Fast CPU-only tests of the main GPT project components.

These smoke tests use miniature models and synthetic token IDs to check
the forward pass, causal masking, training updates, generation and data
caching. They can be run after any code change without a GPU, pretrained
checkpoint, or tokenizer download. They check essential behavior rather
than model quality or full-scale training performance.
"""
import tempfile
import unittest
from pathlib import Path

import torch

from data import build_or_load_text_split
from generation import generate
from model import GPTModel
from train import calc_loss_batch


class ModelSmokeTests(unittest.TestCase):
    # Create a fresh tiny model and input batch for every test to keep results
    # reproducible and independent.
    def setUp(self):
        # Seed the random weight initialization and sampling operations.
        torch.manual_seed(42)
        # Use the same architecture structure as the main model but with a much
        # smaller vocabulary and width.
        self.cfg = {
            "vocab_size": 31, "context_length": 8, "emb_dim": 16,
            "n_heads": 4, "n_layers": 2, "drop_rate": 0.1,
            "qkv_bias": False,
        }
        self.model = GPTModel(self.cfg)
        self.inputs = torch.tensor([[1, 2, 3], [4, 5, 6]])

    # Changing a future token must not change the logits at earlier positions.
    def test_forward_logits_and_causal_mask(self):
        # Disable dropout so differences are caused by the input token and not
        # random masks.
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.inputs)
            other = self.inputs.clone()
            other[:, -1] = 7
            other_logits = self.model(other)
        # Verify the batch, sequence and vocabulary dimensions.
        self.assertEqual(tuple(logits.shape), (2, 3, 31))
        # Compare all positions before the modified final token.
        torch.testing.assert_close(logits[:, :-1], other_logits[:, :-1])

    # Confirm that next-token loss is finite and backpropagation changes a
    # parameter.
    def test_training_update(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        # Save an independent copy of the initial token embedding weights.
        before = self.model.tok_emb.weight.detach().clone()
        # Shift the target tokens forward by one position, as in language-model
        # training.
        targets = torch.tensor([[2, 3, 4], [5, 6, 7]])
        loss = calc_loss_batch(self.inputs, targets, self.model, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss).item())
        # Compute gradients and apply one optimizer step.
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, self.model.tok_emb.weight))

    # Greedy generation should keep the input prompt, append the requested
    # tokens and restore training mode.
    def test_generation_and_mode_restore(self):
        self.model.train()
        result = generate(self.model, self.inputs, max_new_tokens=4,
                          context_size=8, temperature=0)
        self.assertEqual(tuple(result.shape), (2, 7))
        torch.testing.assert_close(result[:, :3], self.inputs)
        self.assertTrue(self.model.training)

    # Exercise the stochastic decoding path and check that sampled IDs belong
    # to the vocabulary.
    def test_top_k_sampling(self):
        result = generate(self.model, self.inputs, max_new_tokens=3,
                          context_size=8, temperature=0.5, top_k=4)
        self.assertEqual(tuple(result.shape), (2, 6))
        self.assertTrue(((result >= 0) & (result < 31)).all().item())


# Check that data-split caching does not return stale text when the corpus
# changes.
class CacheTests(unittest.TestCase):
    def test_changed_corpus_replaces_cache(self):
        # Use a temporary cache so running tests cannot change the repository
        # datasets.
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "split.json"
            self.assertEqual(build_or_load_text_split("abcdefghij", cache, 0.8),
                             ("abcdefgh", "ij"))
            self.assertEqual(build_or_load_text_split("0123456789", cache, 0.8),
                             ("01234567", "89"))
            # Verify the second corpus is also returned on a repeated lookup.
            self.assertEqual(build_or_load_text_split("0123456789", cache, 0.8),
                             ("01234567", "89"))


# Allow this file to be run directly as well as through unittest discovery.
if __name__ == "__main__":
    unittest.main()
