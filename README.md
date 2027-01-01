# LLM From Scratch

An educational decoder-only Transformer implemented in PyTorch, designed to make the full next-token prediction pipeline understandable — from token embeddings and causal self-attention to training, fine-tuning, and text generation.

**Project status:** Active learning and development. The model architecture is implemented directly using PyTorch building blocks rather than a pretrained Transformer class. The GPT-2 tokenizer and optional pretrained weights are reused. This is not a production-scale language model.

## Architecture

```mermaid
flowchart TD
    A["Text"] --> B["GPT-2 tokenizer"]
    B --> C["Token IDs"]
    C --> D["Token + learned<br/>position<br/>embeddings"]
    D --> E["Decoder-only<br/>Transformer<br/>blocks"]
    E --> F["Final layer<br/>normalization"]
    F --> G["Vocabulary<br/>projection /<br/>logits"]
    G --> H["Training: next-<br/>token cross-<br/>entropy"]
    G --> I["Inference:<br/>choose next<br/>token"]
    H --> J["Backpropagation<br/>+ AdamW"]
    I --> K["Append token<br/>and repeat"]
    K --> C
```

Each Transformer block uses pre-layer normalization, causal multi-head self-attention, a GELU feed-forward network, residual connections and dropout. Inference supports greedy decoding and temperature-scaled top-k sampling.

### GPT-2 small configuration

| Setting | Scratch configuration | OpenAI GPT-2 124M initialization |
| --- | ---: | ---: |
| Vocabulary size | 50,257 | 50,257 |
| Embedding dimension | 768 | 768 |
| Transformer blocks | 12 | 12 |
| Attention heads | 12 | 12 |
| Maximum context length | 256 | 1,024 |
| Query/key/value biases | No | Yes |
| Dropout probability | 0.1 | 0.1 |

The training sequence length defaults to 256 tokens, even when the model supports a longer context. Dropout is disabled for validation and inference.

## Setup

Use Python 3.10 or newer and a virtual environment. Install the PyTorch build appropriate for your hardware if GPU acceleration is needed.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPT-2 checkpoint downloads and conversion, install the additional TensorFlow-based loader dependencies instead:

```bash
python -m pip install -r requirements-gpt2.txt
```

The core model trains with PyTorch. TensorFlow is needed only to read the original GPT-2 checkpoint format. The first use of the tokenizer or GPT-2 weights may require an internet connection. Training the 124M model can require several GB of memory and checkpoint disk space; larger GPT-2 variants are much more demanding.

## Run the project

Run commands from the repository root.

### Train the model from random initialization

```bash
python train.py --init-from scratch --checkpoint-path checkpoints/scratch.pth
```

This trains the custom architecture on the included sample story. A small corpus is useful for learning the mechanics, not for producing a broadly capable language model.

### Fine-tune the pretrained GPT-2 124M model

```bash
python train.py --init-from openai-gpt2 --model-size 124M
```

The default checkpoint is `checkpoints/gpt_trained_checkpoint_model_only.pth`. The script downloads pretrained GPT-2 files into `gpt2/` and then updates the custom model on the supplied text. Despite the historical checkpoint filename, new checkpoints also save optimizer state.

### Fine-tune on the Q&A examples

```bash
python train.py --init-from openai-gpt2 --model-size 124M --text-file data/qa_training_expanded.txt --split-cache data/qa_training_expanded-split-cache.json --checkpoint-path checkpoints/gpt2_qa_tuned.pth
```

This is causal language modeling on synthetic question/answer-formatted text, not a general-purpose instruction-tuning or alignment pipeline.

### Generate from a checkpoint

```bash
python generate_from_checkpoint.py --checkpoint-path checkpoints/gpt2_qa_tuned.pth --prompt "Question: what is a computer? Answer:" --max-new-tokens 30 --temperature 0.3 --top-k 40
```

Set `--temperature 0` for greedy decoding. Positive temperature enables stochastic sampling. The generator returns the prompt and generated token IDs, which are converted back to text by the tokenizer.

To continue training from a saved model:

```bash
python train.py --init-from checkpoint --checkpoint-path checkpoints/gpt_trained_checkpoint_model_only.pth
```

This loads model weights and architecture, but the current training entry point initializes a new optimizer. It is not an exact resumption of the previous optimizer trajectory. The default `auto` mode loads a checkpoint if one exists, otherwise initializes from pretrained GPT-2. Load only trusted checkpoints. Older raw state dictionaries without a saved architecture require the matching scratch configuration.

### Notebook and separate demos

- `run_toy_gpt.ipynb`: runnable walkthrough of fine-tuning and checkpoint generation. Launch Jupyter from the project root.
- `python sampling_demo.py`: small terminal demonstration of softmax, temperature and top-k.
- `generate_instruction_model.py`: optional comparison using a separate Hugging Face instruct model (not the custom architecture). Install `requirements-instruct.txt` before using it.

## Training hyperparameters

Edit `config.py` to change the defaults:

| Hyperparameter | Default |
| --- | ---: |
| Number of epochs | 3 |
| Mini-batch size | 2 |
| Learning rate | 0.00005 |
| Weight decay | 0.1 |
| Evaluation frequency (optimizer steps) | 5 |
| Evaluation batches per split | 5 |

The training loop evaluates token-weighted next-token cross-entropy on a 90/10 contiguous text split. The logging counter measures optimizer steps, not epochs. Training and validation losses are stored in the checkpoint. Examples and measured results can be added as experiments are completed.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | GPT model, attention, feed-forward, layer normalization, GELU |
| `config.py` | Architecture and training defaults |
| `data.py` | Tokenization windows, train/validation splits and mini-batches |
| `train.py` | Next-token loss, training, evaluation and checkpoints |
| `pretrained_gpt2.py` | Map pretrained GPT-2 parameters into the custom model |
| `gpt_download.py` | Upstream GPT-2 checkpoint download/conversion utility |
| `generation.py` | Autoregressive decoding and token conversion |
| `generate_from_checkpoint.py` | Checkpoint-based inference CLI |
| `sampling_demo.py` | Decoding educational demo |
| `generate_instruction_model.py` | Separate instruction-model comparison |
| `data/` | Sample story and question/answer text |
| `tests/` | Small CPU smoke tests |

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests use tiny models, synthetic tokens and mocked download responses; they do not download weights or train GPT-2. 

## Limitations and future experiments

- Tiny datasets can lead to overfitting and limited generalization.
- The generation loop recomputes the context each step; KV caching is not implemented.
- Learned absolute positional embeddings are used rather than RoPE.
- Pretrained GPT-2 input and output embeddings remain tied when saved and restored. Older checkpoints lacking this setting are inferred from matching embedding and output tensors.
- Planned investigations include validation perplexity, larger corpora, decoding comparisons and KV caching.

## Acknowledgments

The project draws on Sebastian Raschka’s *Build a Large Language Model (From Scratch)*, OpenAI GPT-2 and PyTorch. See [ATTRIBUTION.md](ATTRIBUTION.md) for details and the scope of the included upstream license.
