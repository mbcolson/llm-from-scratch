"""Project configuration for the commented toy GPT implementation.

Keeping configuration values in one file makes the rest of the project easier to
read and modify.  For example, you can shorten the context length or reduce the
number of layers here without editing the model, training, and generation files.
It also defines repository-relative data and checkpoint paths and the
hyperparameters used by the training entry point.
"""

from pathlib import Path


# -----------------------------------------------------------------------------
# Model configuration
# -----------------------------------------------------------------------------
# This dictionary describes a GPT-2-small-style architecture.  It is still a toy
# training setup because the dataset is tiny, but the layer sizes match the 124M
# GPT-2 small family of models.
GPT_CONFIG_124M = {
    # GPT-2's tokenizer has 50,257 token IDs, including the <|endoftext|> token.
    "vocab_size": 50257,

    # Maximum number of tokens the model can process at once.
    # GPT-2 small used 1024, but 256 is cheaper for a toy training run.
    "context_length": 256,

    # Width of each token embedding and hidden state vector.
    "emb_dim": 768,

    # Number of attention heads in each transformer block.
    # emb_dim must be divisible by n_heads because each head gets emb_dim/n_heads.
    "n_heads": 12,

    # Number of stacked transformer blocks.
    "n_layers": 12,

    # Dropout probability used during training.  Dropout is disabled by model.eval().
    "drop_rate": 0.1,

    # The scratch variant disables Q/K/V biases. Pretrained GPT-2 enables them.
    "qkv_bias": False,
    # Keep scratch input embeddings and output projection independent; the
    # pretrained GPT-2 loader enables weight sharing.
    "tie_weights": False,
}

# -----------------------------------------------------------------------------
# File locations
# -----------------------------------------------------------------------------
# The directory containing this file. Other project files are resolved relative
# to this path so the scripts work regardless of the current notebook/terminal folder.
PROJECT_DIR = Path(__file__).resolve().parent

# Store trained checkpoints in a dedicated folder inside the project directory.
# This keeps the toy model's saved weights grouped with the source code.
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"

# The saved model checkpoint used by training and generation scripts.
CHECKPOINT_PATH = CHECKPOINT_DIR / "gpt_trained_checkpoint_model_only.pth"

# The small training text and the cached train/validation split.
TEXT_FILE_PATH = PROJECT_DIR / "data" / "the-verdict.txt"
TEXT_SPLIT_CACHE_PATH = PROJECT_DIR / "data" / "the-verdict-split-cache.json"


# -----------------------------------------------------------------------------
# Training defaults
# -----------------------------------------------------------------------------
# Number of passes over the training set.
#NUM_EPOCHS = 10
NUM_EPOCHS = 3

# Small batch size keeps memory use manageable on CPU/laptop machines.
BATCH_SIZE = 2

# AdamW optimizer settings commonly used for transformer training.
#LEARNING_RATE = 4e-4
# The learning rate controls the scale of the AdamW optimization update.
LEARNING_RATE = 5e-5
# Decoupled weight decay regularizes the trainable parameters.
WEIGHT_DECAY = 0.1

# Evaluate every EVAL_FREQ optimizer steps, using at most EVAL_ITER batches from
# each split to keep evaluation fast.
EVAL_FREQ = 5
EVAL_ITER = 5

# Prompt used for qualitative samples during training and after loading.
START_CONTEXT = "Every effort moves you"
