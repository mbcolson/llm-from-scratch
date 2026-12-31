"""Data loading and batching utilities for the toy GPT project.

The model learns next-token prediction from a plain text file.  This file handles
three jobs:
1. Download or load the text.
2. Split the text into train/validation sections.
3. Convert text into overlapping input/target token windows for PyTorch.

Both training and validation use the same shifted-token construction, but
only the training loader is shuffled.
"""

import json
from pathlib import Path
from typing import Tuple

import requests
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# Public-domain sample text used in the original learning notebook.
DEFAULT_TEXT_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "main/ch02/01_main-chapter-code/the-verdict.txt"
)


class GPTDataset(Dataset):
    """Sliding-window dataset for next-token prediction.

    For a token sequence like:
        [10, 20, 30, 40, 50]

    and max_length=4, the dataset produces:
        input:  [10, 20, 30, 40]
        target: [20, 30, 40, 50]

    The model sees the input sequence and learns to predict each target token.
    """

    # Build all input/target training windows from the raw text. This prepares the
    # dataset once up front so __getitem__ can return tensors quickly during training.
    def __init__(self, text: str, tokenizer, max_length: int, stride: int) -> None:
        # A window must contain tokens and slide forward by a positive number
        # of positions.
        if max_length <= 0 or stride <= 0:
            raise ValueError("max_length and stride must be positive.")

        # Store token tensors in memory.  This is fine for a tiny toy dataset.
        self.input_ids = []
        self.target_ids = []

        # Convert all text to GPT-2 token IDs.  The special end-of-text token is
        # allowed in case the text contains it.
        token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

        # Need at least max_length + 1 tokens so the target can be shifted by one.
        if len(token_ids) <= max_length:
            raise ValueError(
                "The tokenized text must contain more tokens than max_length. "
                f"Got {len(token_ids)} tokens and max_length={max_length}."
            )

        # Build windows of length max_length.  The stride controls overlap:
        # - stride=max_length gives non-overlapping windows.
        # - smaller stride gives overlapping windows and more examples.
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]

            # Store as long tensors because embedding layers expect integer IDs.
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    # Return how many sliding-window examples were created. DataLoader uses this
    # value to know how many batches are available.
    def __len__(self) -> int:
        # Number of input/target windows available.
        return len(self.input_ids)

    # Fetch one input/target pair by index. Each pair is already stored as
    # integer tensors that can be batched by PyTorch.
    def __getitem__(self, idx: int):
        # Return one training example.
        return self.input_ids[idx], self.target_ids[idx]


# Create a PyTorch DataLoader for next-token prediction batches. This wraps the
# GPTDataset so training receives batched input and target tensors.
def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader that returns input/target token batches."""

    # Use the same GPT-2 tokenizer as the model's vocabulary size expects.
    tokenizer = tiktoken.get_encoding("gpt2")

    # Build the dataset of shifted token windows.
    dataset = GPTDataset(text, tokenizer, max_length=max_length, stride=stride)

    # DataLoader groups examples into batches of shape:
    # input_batch:  [batch_size, max_length]
    # target_batch: [batch_size, max_length]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


# Load the local training text if it exists, otherwise download it once. The
# returned string is the raw corpus used to build train and validation datasets.
def load_or_download_text(file_path: Path, url: str = DEFAULT_TEXT_URL) -> str:
    """Load the training text, downloading it only if it is missing."""

    file_path = Path(file_path)

    # Download the sample text once and reuse it on later runs.
    if not file_path.exists():
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(response.text, encoding="utf-8")

    # Read and return the local text file.
    return file_path.read_text(encoding="utf-8")


# Create or reuse a cached train/validation text split. Caching keeps repeated
# runs stable and avoids changing the split every time the script is executed.
def build_or_load_text_split(
    text_data: str,
    cache_path: Path,
    train_ratio: float = 0.90,
) -> Tuple[str, str]:
    """Split text into train/validation portions and cache that split.

    The original notebook called this a token cache, but it stores text slices,
    not token IDs.  The corrected name avoids that confusion.
    """

    cache_path = Path(cache_path)

    # Reuse the same split if it already exists so repeated runs are stable.
    # Basic validation keeps mistakes obvious.
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")

    # Split by character index.  This is simple and fine for the toy corpus;
    # the DataLoader tokenizes each split afterward.
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    # Check cached text against the current split, rather than blindly reusing
    # it when the source corpus or split ratio changes.
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        # Malformed JSON or an unreadable text encoding indicates a corrupted
        # cache; regenerate it from the source text.
        except (ValueError, UnicodeError):
            cache = None
        if isinstance(cache, dict) and cache.get("train_data") == train_data and cache.get("val_data") == val_data:
            return cache["train_data"], cache["val_data"]

    # Replace the cache atomically so an interrupted write cannot corrupt it.
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    temp_path.write_text(json.dumps({"train_data": train_data, "val_data": val_data}), encoding="utf-8")
    # Publish the complete cache only after the temporary file has been
    # written.
    temp_path.replace(cache_path)

    return train_data, val_data
