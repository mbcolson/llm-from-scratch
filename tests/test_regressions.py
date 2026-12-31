"""Regression tests for bugs identified during the project review.

The tests exercise checkpoint weight tying, GPT-2 tensor mapping, generation
edge cases, data windows, loss averaging, and failed downloads. They use
small synthetic inputs and mocked network responses to avoid requiring
pretrained checkpoints, TensorFlow, a GPU, or an internet connection.
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import requests
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import GPTDataset, build_or_load_text_split
from generation import generate, generate_text_simple
from generate_from_checkpoint import load_model_from_checkpoint
from gpt_download import download_file
from model import GPTModel
from pretrained_gpt2 import load_weights_into_gpt, build_gpt2_config
from train import calc_loss_batch, calc_loss_loader, evaluate_model, save_checkpoint, restore_model

# Keep fixtures small and CPU-only so developers can run this suite quickly on
# different platforms.
CPU = torch.device("cpu")
CFG = dict(vocab_size=31, context_length=8, emb_dim=16, n_heads=4,
           n_layers=1, drop_rate=0.1, qkv_bias=True)
TOKENS = torch.tensor([[1, 2, 3], [4, 5, 6]])


# Verify that model reconstruction preserves both numerical predictions and
# parameter-sharing semantics.
class CheckpointTests(unittest.TestCase):
    # Save and reload an explicitly tied model; both embedding names must refer
    # to one Parameter.
    def test_tied_weights_roundtrip(self):
        model = GPTModel({**CFG, "tie_weights": True}).eval()
        # Capture the original predictions so the reconstructed model can be
        # compared exactly within floating-point tolerance.
        before = model(TOKENS).detach()
        # Isolate the checkpoint file and suppress routine checkpoint-loader
        # logging.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "model.pth"
            save_checkpoint(model, path, 1, [], [], [])
            restored = load_model_from_checkpoint(path, CPU)
            self.assertIs(restored.tok_emb.weight, restored.out_head.weight)
            torch.testing.assert_close(restored(TOKENS), before)
            # Check the lower-level restoration used for continued training as
            # well as the inference wrapper.
            resumed = restore_model(path, CPU)
            self.assertIs(resumed.tok_emb.weight, resumed.out_head.weight)

    # Older checkpoints omit the tie_weights flag, so exercise both possible
    # parameter configurations.
    def test_legacy_tied_and_untied(self):
        for tied in (True, False):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                model = GPTModel(CFG)
                if tied:
                    model.out_head.weight = model.tok_emb.weight
                path = Path(tmp) / "legacy.pth"
                # Construct the historical checkpoint format without the
                # explicit sharing metadata.
                torch.save({"config": CFG, "model_state_dict": model.state_dict()}, path)
                restored = restore_model(path, CPU)
                self.assertEqual(restored.out_head.weight is restored.tok_emb.weight, tied)

    def test_pretrained_mapping(self):
        # Construct a GPT-2-format parameter dictionary with non-symmetric matrices.
        rng = np.random.default_rng(42)
        d, v, c = CFG["emb_dim"], CFG["vocab_size"], CFG["context_length"]
        def a(*shape):
            return rng.standard_normal(shape).astype(np.float32)
        block = {"attn": {"c_attn": {"w": a(d, 3*d), "b": a(3*d)},
                          "c_proj": {"w": a(d,d), "b": a(d)}},
                 "mlp": {"c_fc": {"w": a(d,4*d), "b": a(4*d)},
                         "c_proj": {"w": a(4*d,d), "b": a(d)}},
                 "ln_1": {"g": a(d), "b": a(d)}, "ln_2": {"g": a(d), "b": a(d)}}
        # Assemble synthetic arrays in the structure produced by the TensorFlow
        # checkpoint reader.
        params = {"wpe": a(c,d), "wte": a(v,d), "blocks": [block], "g": a(d), "b": a(d)}
        model = GPTModel(CFG)
        load_weights_into_gpt(model, params)
        att = model.trf_blocks[0].att
        # Compare each separated and transposed Q/K/V matrix and its bias with
        # the expected source slice.
        for layer, w, bias in zip((att.W_query, att.W_key, att.W_value),
                                  np.split(block["attn"]["c_attn"]["w"],3,-1),
                                  np.split(block["attn"]["c_attn"]["b"],3)):
            torch.testing.assert_close(layer.weight, torch.from_numpy(w.T))
            torch.testing.assert_close(layer.bias, torch.from_numpy(bias))
        torch.testing.assert_close(model.trf_blocks[0].ff.layers[0].weight,
                                   torch.from_numpy(block["mlp"]["c_fc"]["w"].T))
        torch.testing.assert_close(model.final_norm.scale, torch.from_numpy(params["g"]))
        self.assertIs(model.tok_emb.weight, model.out_head.weight)
        self.assertTrue(build_gpt2_config("124M")["tie_weights"])


# Exercise validation errors, exact top-k filtering, extremely low
# temperatures, and batched stopping.
class GenerationTests(unittest.TestCase):
    # An invalid prompt must fail clearly, and a model error must not leave a
    # training model in evaluation mode.
    def test_empty_prompt_and_failure_mode(self):
        model = GPTModel(CFG).train()
        with self.assertRaisesRegex(ValueError, "non-empty"):
            generate(model, TOKENS[:, :0], 2, 8)
        with self.assertRaises(ValueError):
            generate(model, torch.ones((1, 9), dtype=torch.long), 1, 9)
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            generate_text_simple(model, TOKENS, -1, 8)

    # The fixed model intentionally returns equal highest logits, so top_k=1
    # must still select exactly one candidate.
    def test_top_k_ties_and_tiny_temperature(self):
        class Fixed(torch.nn.Module):
            def forward(self, idx):
                return torch.tensor([9., 9., 9., 1.]).expand(*idx.shape, 4)
        model = Fixed()
        expected = torch.topk(torch.tensor([9., 9., 9., 1.]), 1).indices.item()
        result = generate(model, torch.ones((4,1), dtype=torch.long), 8, 8,
                          top_k=1, temperature=1e-100)
        self.assertTrue((result[:, 1:] == expected).all().item())

    # The fixed model generates EOS at different iterations for each batch row.
    def test_batch_eos(self):
        class Fixed(torch.nn.Module):
            def forward(self, idx):
                out = torch.zeros((*idx.shape, 4))
                out[0, -1, 3] = 9
                out[1, -1, 3 if idx.shape[1] > 1 else 2] = 9
                return out
        result = generate(Fixed(), torch.ones((2,1), dtype=torch.long), 10, 8, eos_id=3)
        # The earlier finished row must keep EOS while the other row continues,
        # then the whole batch stops.
        self.assertEqual(result.tolist(), [[1,3,3],[1,2,3]])


# Verify token-window construction, cache recovery and evaluation over
# differently sized batches.
class DataAndEvaluationTests(unittest.TestCase):
    # Use a stand-in tokenizer that maps character positions to deterministic
    # token IDs.
    def test_training_windows_shift(self):
        class FakeTokenizer:
            def encode(self, text, **kwargs):
                return list(range(len(text)))
        ds = GPTDataset("abcdefgh", FakeTokenizer(), 4, 2)
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds[1][0].tolist(), [2,3,4,5])
        # The target window should be the input window shifted forward by one
        # token.
        self.assertEqual(ds[1][1].tolist(), [3,4,5,6])
        with self.assertRaises(ValueError):
            GPTDataset("abc", FakeTokenizer(), 0, 1)

    # Simulate an interrupted write by storing invalid JSON, then rebuild from
    # the original corpus.
    def test_corrupt_cache_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "split.json"
            cache.write_text("{broken")
            self.assertEqual(build_or_load_text_split("abcdefghij", cache, .8), ("abcdefgh","ij"))

    # The final batch has one example instead of two; its loss must be weighted
    # by its token count.
    def test_token_weighted_loss(self):
        model = GPTModel(CFG).eval()
        x = torch.tensor([[1,2],[3,4],[5,6]])
        y = torch.tensor([[2,3],[4,5],[6,7]])
        loader = DataLoader(TensorDataset(x,y), batch_size=2)
        # Compare batch-by-batch evaluation to one forward pass over all three
        # sequences.
        with torch.no_grad():
            expected = calc_loss_batch(x,y,model,CPU).item()
            actual = calc_loss_loader(loader, model, CPU)
        self.assertAlmostEqual(actual, expected, places=6)
        # Confirm that evaluation preserves the caller model's evaluation mode.
        evaluate_model(model, loader, loader, CPU, 2)
        self.assertFalse(model.training)


# Mock HTTP and progress reporting so download failure logic can be tested
# without remote resources.
class DownloadTests(unittest.TestCase):
    def test_truncated_download_preserves_existing_file(self):
        # Advertise six bytes but return only three to emulate a truncated
        # transfer.
        class Reply:
            headers = {"Content-Length": "6"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def raise_for_status(self): pass
            def iter_content(self, **kwargs): yield b"abc"
        # Provide the small part of the progress-bar interface used by the
        # downloader.
        class Progress:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def update(self, count): pass
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"file"
            # Start with a preexisting local file that must survive the failed
            # replacement.
            path.write_bytes(b"old")
            with patch.dict(sys.modules, {"tqdm": SimpleNamespace(tqdm=Progress)}), patch("gpt_download.requests.get", return_value=Reply()):
                with self.assertRaises(requests.exceptions.RequestException):
                    download_file("https://example.test/file", path)
            self.assertEqual(path.read_bytes(), b"old")
            # Ensure the partial temporary download was removed.
            self.assertFalse(Path(str(path)+".tmp").exists())


# Support direct invocation or standard unittest discovery.
if __name__ == "__main__":
    unittest.main()
