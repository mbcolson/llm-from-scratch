"""
train.py

Train, evaluate, checkpoint, and sample from the toy GPT model.
This is the main orchestration script: it connects the tokenizer, data
loaders, custom GPT architecture, AdamW optimization, loss evaluation and
checkpoint storage. It supports random initialization, pretrained GPT-2
initialization and additional training on previously saved weights.

Supported model initialization modes:

1. auto
   Default. If the checkpoint file exists, load your trained checkpoint.
   Otherwise, load OpenAI GPT-2 pretrained weights and fine-tune from there.

2. scratch
   Start with random GPTModel weights and train on the selected text file.

3. openai-gpt2
   Force loading OpenAI GPT-2 pretrained weights into GPTModel, then fine-tune
   on the selected text file. This ignores any existing local checkpoint.

4. checkpoint
   Force loading one of your own saved checkpoints, then continue training
   with a newly initialized optimizer.

Example commands:

    python train.py

    python train.py --init-from scratch

    python train.py --init-from openai-gpt2 --model-size 124M

    python train.py --init-from checkpoint \
        --checkpoint-path checkpoints/gpt_trained_checkpoint_model_only.pth

By default, the script uses data/the-verdict.txt. If that file does not exist,
it will be downloaded by load_or_download_text(...).
"""

from __future__ import annotations

# argparse lets this script accept command-line options such as:
#   python train.py --init-from openai-gpt2
import argparse

# shutil is used to check available disk space before saving checkpoints.
import shutil

# Path gives a cleaner, cross-platform way to work with file/folder paths.
from pathlib import Path

# Type hints for function inputs/outputs.
from typing import Iterable, Optional, Tuple
from itertools import islice

# tiktoken provides the GPT-2 tokenizer used to convert text into token IDs
# and convert generated token IDs back into readable text.
import tiktoken

# PyTorch is used for tensors, model training, loading checkpoints,
# selecting CPU/GPU devices, and optimization.
import torch

from config import (
    BATCH_SIZE,              # Number of training examples processed at once.
    CHECKPOINT_PATH,         # Default path for saving/loading checkpoints.
    EVAL_FREQ,               # How often to run evaluation, measured in steps.
    EVAL_ITER,               # Number of batches used for loss estimation.
    GPT_CONFIG_124M,         # Base GPT model architecture configuration.
    LEARNING_RATE,           # AdamW optimizer learning rate.
    NUM_EPOCHS,              # Number of full passes through the training data.
    START_CONTEXT,           # Prompt used for sample generation.
    TEXT_FILE_PATH,          # Default local path to the training text.
    TEXT_SPLIT_CACHE_PATH,   # Default path for cached train/val split.
    WEIGHT_DECAY,            # AdamW regularization strength.
)

# Data-loading utilities for the training text.
from data import (
    # Loads the default text file if it exists.
    # If it does not exist, downloads the default "the-verdict.txt" file.
    load_or_download_text,

    # Splits the full text into training and validation sections.
    # It can reuse a cached split so repeated runs stay consistent.
    build_or_load_text_split,

    # Converts raw text into PyTorch DataLoaders of input/target token batches.
    create_dataloader,
)

# Text generation helpers.
from generation import generate, text_to_token_ids, token_ids_to_text

# GPTModel is your custom GPT architecture.
from model import GPTModel


def parse_args():
    """Read command-line options for training and model initialization."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--init-from",
        choices=["auto", "scratch", "openai-gpt2", "checkpoint"],
        default="auto",
        help=(
            "How to initialize the model. "
            "Use 'auto' to load the checkpoint if it exists, otherwise OpenAI GPT-2; "
            "'scratch' for random weights; "
            "'openai-gpt2' to force OpenAI GPT-2 pretrained weights; "
            "or 'checkpoint' to force resuming from your own checkpoint."
        ),
    )

    parser.add_argument(
        "--model-size",
        choices=["124M", "355M", "774M", "1558M"],
        default="124M",
        help="Which OpenAI GPT-2 model size to use when --init-from openai-gpt2.",
    )

    parser.add_argument(
        "--gpt2-dir",
        type=str,
        default="gpt2",
        help="Folder where downloaded OpenAI GPT-2 files are stored.",
    )

    parser.add_argument(
        "--text-file",
        type=str,
        default=str(TEXT_FILE_PATH),
        help=(
            "Training text file. If the default corpus is absent, it is downloaded."
        ),
    )

    parser.add_argument(
        "--split-cache",
        type=str,
        default=str(TEXT_SPLIT_CACHE_PATH),
        help="Path where the cached train/validation split is saved.",
    )

    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=str(CHECKPOINT_PATH),
        help=(
            "Checkpoint path used when --init-from checkpoint, "
            "and also where the newly trained model is saved."
        ),
    )
    
    parser.add_argument(
        "--train-context-length",
        type=int,
        default=256,
        help=(
            "Token sequence length used for training batches. "
            "This can be smaller than the model's maximum context length."
        ),
    )

    return parser.parse_args()


def get_device() -> torch.device:
    """Choose the best available PyTorch device.

    Priority:
    1. CUDA GPU if available.
    2. Apple MPS if available and the PyTorch version is new enough.
    3. CPU as a safe fallback.
    """

    if torch.cuda.is_available():
        return torch.device("cuda")

    # getattr keeps this safe even on PyTorch builds without an MPS backend.
    mps_backend = getattr(torch.backends, "mps", None)

    if mps_backend is not None and mps_backend.is_available():
        # Be conservative about MPS stability.
        # If the installed PyTorch version is older, fall back to CPU.
        major, minor = map(int, torch.__version__.split(".")[:2])

        if (major, minor) >= (2, 0):
            return torch.device("mps")

    return torch.device("cpu")


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: GPTModel,
    device: torch.device,
) -> torch.Tensor:
    """Compute next-token prediction loss for one mini-batch.

    input_batch shape:  [batch_size, num_tokens]
    target_batch shape: [batch_size, num_tokens]
    logits shape:       [batch_size, num_tokens, vocab_size]
    """

    # Ensure input data and target data are on the same device as the model.
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Forward pass: produce vocabulary logits at every token position.
    logits = model(input_batch)

    # cross_entropy expects predictions shaped as [N, vocab_size]
    # and targets shaped as [N].
    #
    # logits.flatten(0, 1) changes:
    #   [batch_size, num_tokens, vocab_size]
    # into:
    #   [batch_size * num_tokens, vocab_size]
    #
    # target_batch.flatten() changes:
    #   [batch_size, num_tokens]
    # into:
    #   [batch_size * num_tokens]
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten(),
    )

    return loss


def calc_loss_loader(
    data_loader: Iterable,
    model: GPTModel,
    device: torch.device,
    num_batches: Optional[int] = None,
) -> float:
    """Average the loss over a DataLoader.

    num_batches can limit evaluation to a few batches. This makes frequent
    validation faster during toy training.
    """

    # An empty split cannot produce a meaningful average loss.
    if len(data_loader) == 0:
        raise ValueError("Cannot evaluate an empty data loader.")
    if num_batches is not None and num_batches <= 0:
        raise ValueError("num_batches must be positive.")

    # Accumulate the sum of token losses and number of target tokens
    # separately. This weights partial batches correctly.
    total_loss = 0.0
    total_tokens = 0
    # islice stops iteration at the requested evaluation budget without pulling
    # an extra batch.
    batches = data_loader if num_batches is None else islice(data_loader, num_batches)
    for input_batch, target_batch in batches:
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        # Cross entropy returns a mean over the target tokens. Multiply by the
        # token count to recover the sum.
        count = target_batch.numel()
        total_loss += loss.item() * count
        total_tokens += count
    # Divide by the total target-token count rather than the number of batches.
    return total_loss / total_tokens


def evaluate_model(
    model: GPTModel,
    train_loader,
    val_loader,
    device: torch.device,
    eval_iter: int,
) -> Tuple[float, float]:
    """Measure train and validation loss without updating model weights."""

    # Remember the original mode; validation must not change the surrounding
    # training or inference workflow.
    was_training = model.training
    model.eval()
    try:
        # Evaluation needs forward passes only, so skip construction of the
        # gradient graph.
        with torch.no_grad():
            return (
                calc_loss_loader(train_loader, model, device, eval_iter),
                calc_loss_loader(val_loader, model, device, eval_iter),
            )
    finally:
        # Restore the previous mode even if loss computation failed.
        model.train(was_training)


def generate_and_print_sample(
    model: GPTModel,
    tokenizer,
    device: torch.device,
    start_context: str,
) -> None:
    """Generate a short sample so training progress is human-readable."""

    # The context window is stored as the number of rows in the positional
    # embedding table.
    context_size = model.pos_emb.weight.shape[0]

    # Convert prompt text to token IDs on the correct device.
    encoded = text_to_token_ids(start_context, tokenizer, device=device)

    # temperature=0.0 means greedy decoding for a stable progress sample.
    token_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=50,
        context_size=context_size,
        temperature=0.0,
    )

    # Decode tokens and print on one line.
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))


def train_model_simple(
    model: GPTModel,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer,
):
    """Basic next-token training loop for the toy GPT model."""

    # Reject invalid training and evaluation budgets before entering the
    # optimization loop.
    if num_epochs <= 0 or eval_freq <= 0 or eval_iter <= 0:
        raise ValueError("num_epochs, eval_freq and eval_iter must be positive.")
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Training and validation loaders must contain batches.")

    # These lists are saved in the checkpoint so progress can be inspected later.
    train_losses = []
    val_losses = []
    track_tokens_seen = []

    # Count how many training tokens and optimizer steps have been processed.
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            # Clear old gradients.
            # set_to_none=True can be faster and use less memory.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass and loss calculation.
            loss = calc_loss_batch(input_batch, target_batch, model, device)

            # Backpropagation computes gradients for all trainable parameters.
            loss.backward()

            # AdamW updates model weights using the gradients.
            optimizer.step()

            # Track progress counters.
            tokens_seen += input_batch.numel()
            global_step += 1

            # Periodically evaluate on train and validation batches.
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    eval_iter=eval_iter,
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Ep {epoch + 1} "
                    f"(Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        # Print a qualitative sample after each epoch.
        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def save_checkpoint(
    model: GPTModel,
    checkpoint_path: Path,
    epoch: int,
    train_losses: list,
    val_losses: list,
    tokens_seen: list,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> None:
    """Save model state, metrics, config, and optionally optimizer state."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Print available disk space before writing a potentially large file.
    free_gb = shutil.disk_usage(checkpoint_path.parent).free / (1024**3)
    print(f"Free disk space in checkpoint folder: {free_gb:.2f} GB")

    # Move weights to CPU before saving so the checkpoint can load on machines
    # without the original training device.
    checkpoint = {
        "model_state_dict": {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        },
        "epoch": epoch,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": tokens_seen,
        # Persist the actual weight-sharing relationship, not just the original
        # configuration flag.
        "config": {**model.cfg, "tie_weights": model.out_head.weight is model.tok_emb.weight},
    }

    # Save optimizer state only if provided.
    # This supports continuing training later.
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    # Write to a temporary path first, then replace the checkpoint.
    # This reduces the chance of leaving behind a corrupted checkpoint if the
    # process is interrupted during save.
    temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    if temp_path.exists():
        temp_path.unlink()

    torch.save(checkpoint, temp_path, _use_new_zipfile_serialization=False)
    temp_path.replace(checkpoint_path)

    print(f"Saved checkpoint to {checkpoint_path}")


def load_checkpoint(
    model: GPTModel,
    checkpoint_path: Path,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    """Load model state and optionally optimizer state."""

    checkpoint_path = Path(checkpoint_path)

    # map_location makes CPU/GPU checkpoint loading portable.
    checkpoint = read_checkpoint(checkpoint_path)
    # Loading values into an existing model cannot recreate parameter sharing,
    # so reject mismatched architectures here.
    if checkpoint_config(checkpoint)["tie_weights"] != (model.out_head.weight is model.tok_emb.weight):
        raise ValueError("Model weight tying does not match the checkpoint. Use restore_model().")

    # Support checkpoints saved as:
    #   {"model_state_dict": ...}
    # or raw state_dict files.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)

    # Restore optimizer state only if the checkpoint contains it and the caller
    # supplied an optimizer.
    if (
        optimizer is not None
        and isinstance(checkpoint, dict)
        and "optimizer_state_dict" in checkpoint
    ):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print(f"Loaded checkpoint from {checkpoint_path}")

    if isinstance(checkpoint, dict):
        print(f"Checkpoint was saved after epoch {checkpoint.get('epoch', 'unknown')}")

    return checkpoint if isinstance(checkpoint, dict) else {}


def resolve_init_from(args) -> str:
    """Resolve the requested initialization mode.

    In auto mode, prefer your trained checkpoint when it exists. If no local
    checkpoint exists yet, fall back to OpenAI GPT-2 pretrained weights.
    """

    # Explicit initialization choices override the automatic checkpoint-
    # selection behavior.
    if args.init_from != "auto":
        return args.init_from

    checkpoint_path = Path(args.checkpoint_path)

    if checkpoint_path.exists():
        print(f"Auto init: found checkpoint at {checkpoint_path}; using trained checkpoint.")
        return "checkpoint"

    print(
        f"Auto init: no checkpoint found at {checkpoint_path}; "
        f"using OpenAI GPT-2 {args.model_size} weights."
    )
    return "openai-gpt2"


def read_checkpoint(checkpoint_path: Path) -> dict:
    """Read a tensor-only checkpoint on CPU before allocating a model."""
    # Load tensor data on CPU first to avoid immediately allocating a large
    # checkpoint on the accelerator. Use only trusted files.
    return torch.load(checkpoint_path, map_location="cpu", weights_only=True)


# Accept both checkpoint dictionaries containing metadata and older raw state
# dictionaries.
def checkpoint_state(checkpoint: dict) -> dict:
    return checkpoint.get("model_state_dict", checkpoint)


def checkpoint_config(checkpoint: dict) -> dict:
    """Use saved configuration; recover weight tying for older checkpoints."""
    # Copy the saved architecture configuration so checkpoint reconstruction
    # does not modify the original metadata.
    config = dict(checkpoint.get("config", GPT_CONFIG_124M))
    state = checkpoint_state(checkpoint)
    if "tie_weights" not in checkpoint.get("config", {}):
        # Older GPT-2 checkpoints omitted this flag. Matching tensors imply
        # the original tied weights; preserve independently trained weights.
        embedding = state.get("tok_emb.weight")
        head = state.get("out_head.weight")
        config["tie_weights"] = (
            embedding is not None and head is not None
            and torch.equal(embedding, head)
        )
    # A checkpoint claiming shared weights must contain matching values for
    # both parameter names.
    if config["tie_weights"] and not torch.equal(state["tok_emb.weight"], state["out_head.weight"]):
        raise ValueError("Checkpoint declares tied weights, but the tensors differ.")
    return config


# Convenience helper for callers that need the configuration without
# constructing a model.
def get_checkpoint_config(checkpoint_path: Path) -> dict:
    return checkpoint_config(read_checkpoint(checkpoint_path))


# Load a checkpoint once, reconstruct its architecture including parameter
# sharing, and then transfer the model.
def restore_model(checkpoint_path: Path, device: torch.device) -> GPTModel:
    checkpoint = read_checkpoint(checkpoint_path)
    # Create the correct parameter shapes and sharing relationships before
    # copying saved tensors.
    model = GPTModel(checkpoint_config(checkpoint))
    model.load_state_dict(checkpoint_state(checkpoint))
    model.to(device)
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"Checkpoint was saved after epoch {checkpoint.get('epoch', 'unknown')}")
    return model


def create_model_from_args(args, device: torch.device):
    """Create the model based on the command-line option --init-from.

    Supported options:

    auto:
        Default. If args.checkpoint_path exists, resume from that checkpoint.
        Otherwise, initialize from OpenAI GPT-2 pretrained weights.

    scratch:
        Start with random weights.

    openai-gpt2:
        Force starting with OpenAI GPT-2 pretrained weights.

    checkpoint:
        Force starting with one of your own saved checkpoints.
    """

    init_from = resolve_init_from(args)

    if init_from == "scratch":
        # Use your normal simple GPT config.
        config = GPT_CONFIG_124M.copy()

        # Create a randomly initialized model.
        model = GPTModel(config)

        print("Initialized model from scratch.")

    elif init_from == "openai-gpt2":
        # Import this only when needed.
        # This lets scratch/checkpoint mode run even if gpt_download.py is missing.
        from pretrained_gpt2 import create_pretrained_gpt2

        # Create a model and fill it with OpenAI GPT-2 pretrained weights.
        model, config = create_pretrained_gpt2(
            model_size=args.model_size,
            models_dir=args.gpt2_dir,
            device=device,
        )

        print(f"Initialized model from OpenAI GPT-2 {args.model_size} weights.")

    elif init_from == "checkpoint":
        # Continue from saved model parameters. The main training workflow
        # starts a new AdamW optimizer.
        model = restore_model(Path(args.checkpoint_path), device)
        config = model.cfg.copy()

        print("Initialized model from trained checkpoint.")

    else:
        raise ValueError(f"Unknown init_from option: {init_from}")

    # Make sure the model is on the selected device.
    model.to(device)

    return model, config


def main() -> None:
    """Train the model, save a checkpoint, then generate a sample."""

    # Read command-line options.
    args = parse_args()

    # Create tokenizer once and pass it where needed.
    tokenizer = tiktoken.get_encoding("gpt2")

    # Pick CPU/GPU device.
    device = get_device()
    print(f"Using {device} device.")

    # Fix the seed so generation/training behavior is more reproducible.
    torch.manual_seed(123)

    # Create the model first because its config decides the context length
    # used by the DataLoaders.
    model, config = create_model_from_args(args, device)
    
    train_context_length = min(args.train_context_length, config["context_length"])
    # The training sequence length can be less than the architecture maximum
    # but cannot be zero or negative.
    if train_context_length <= 0:
        raise ValueError("Training context length must be positive.")

    # Put the model in training mode before training/fine-tuning.
    model.train()

    # Make sure the data folder exists.
    Path(args.text_file).parent.mkdir(parents=True, exist_ok=True)

    # Load the training text.
    # If data/the-verdict.txt does not exist, this downloads the default text.
    text_path = Path(args.text_file)
    # Only the default story has a known download source. Do not silently
    # substitute it for a missing custom corpus.
    if not text_path.exists() and text_path.resolve() != TEXT_FILE_PATH.resolve():
        raise FileNotFoundError(f"Training text does not exist: {text_path}")
    text_data = load_or_download_text(text_path)

    # Make sure the split-cache folder exists.
    # Give custom corpora their own cache unless the caller explicitly provided
    # an alternate path.
    if args.split_cache == str(TEXT_SPLIT_CACHE_PATH) and text_path.resolve() != TEXT_FILE_PATH.resolve():
        args.split_cache = str(text_path.with_name(text_path.stem + "-split-cache.json"))
    # Prevent the cache or checkpoint writer from accidentally overwriting
    # training text or each other.
    if len({text_path.resolve(), Path(args.split_cache).resolve(), Path(args.checkpoint_path).resolve()}) != 3:
        raise ValueError("Text, split cache and checkpoint paths must be different files.")
    Path(args.split_cache).parent.mkdir(parents=True, exist_ok=True)

    # Build or reuse a cached train/validation split.
    train_data, val_data = build_or_load_text_split(
        text_data=text_data,
        cache_path=Path(args.split_cache),
        train_ratio=0.90,
    )
    
    # Create overlapping next-token windows and shuffle their order between
    # training epochs. Keep a final partial batch.
    train_loader = create_dataloader(
        train_data,
        batch_size=BATCH_SIZE,
        max_length=train_context_length,
        stride=max(1, train_context_length // 2),
        shuffle=True,
        drop_last=False,
    )

    # Keep validation windows in their original order and evaluate even the
    # final partial batch.
    val_loader = create_dataloader(
        val_data,
        batch_size=BATCH_SIZE,
        max_length=train_context_length,
        stride=max(1, train_context_length // 2),
        shuffle=False,
        drop_last=False,
    )


    # AdamW is the standard optimizer choice for transformer language models.
    # Initialize AdamW for this training run, including runs that start from
    # saved weights.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("Training model...")

    # Pass the model, datasets and hyperparameters to the shared optimization
    # and evaluation loop.
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context=START_CONTEXT,
        tokenizer=tokenizer,
    )

    # Save the trained or fine-tuned model.
    save_checkpoint(
        model=model,
        checkpoint_path=Path(args.checkpoint_path),
        epoch=NUM_EPOCHS,
        train_losses=train_losses,
        val_losses=val_losses,
        tokens_seen=tokens_seen,
        optimizer=optimizer,
    )

    # Final sample using stochastic decoding.
    model.eval()

    token_ids = generate(
        model=model,
        idx=text_to_token_ids(START_CONTEXT, tokenizer, device=device),
        max_new_tokens=50,

        # Use the selected model's context length, not always GPT_CONFIG_124M.
        context_size=config["context_length"],

        temperature=1.0,
        top_k=25,

        # GPT-2 <|endoftext|> token ID.
        eos_id=50256,
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


# Allow other modules to import training helpers without launching a training
# run.
if __name__ == "__main__":
    main()
