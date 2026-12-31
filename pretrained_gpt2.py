"""
pretrained_gpt2.py

Helper utilities for loading OpenAI GPT-2 pretrained weights into our own
GPTModel implementation.

This file does NOT train the model.
It only:
1. Downloads OpenAI GPT-2 weights if needed.
2. Builds a matching GPTModel configuration.
3. Copies the downloaded GPT-2 weights into our model.

This bridge is responsible for reconciling checkpoint tensor layouts with
PyTorch Linear layers. The training entry point can then fine-tune the
resulting custom GPTModel.
"""

import numpy as np
import torch

from model import GPTModel
from config import GPT_CONFIG_124M


# These are the architecture settings for the official OpenAI GPT-2 model sizes.
# The 124M model is the "small" GPT-2 model.
GPT2_MODEL_CONFIGS = {
    "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "774M": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "1558M": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}


def build_gpt2_config(model_size: str = "124M") -> dict:
    """
    Create a config dictionary that matches one of OpenAI's GPT-2 models.

    We start from GPT_CONFIG_124M because it already contains common settings
    such as vocab_size, drop_rate, and qkv_bias. Then we override the parts that
    depend on the selected GPT-2 model size.
    """

    # Reject unsupported model sizes before looking up their architecture
    # metadata.
    if model_size not in GPT2_MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model_size={model_size}. "
            f"Choose from {list(GPT2_MODEL_CONFIGS.keys())}."
        )

    # Start with your existing base config.
    config = GPT_CONFIG_124M.copy()

    # Override architecture values such as emb_dim, n_layers, and n_heads.
    config.update(GPT2_MODEL_CONFIGS[model_size])

    # Official GPT-2 uses a 1024-token context length.
    # Official GPT-2 attention layers also use query/key/value biases.
    config.update(
        {
            "context_length": 1024,
            "qkv_bias": True,
            # The original GPT-2 uses the same parameter for token embeddings
            # and final vocabulary projection.
            "tie_weights": True,
        }
    )

    return config


def assign(left: torch.Tensor, right) -> torch.nn.Parameter:
    """
    Convert a NumPy array from the downloaded GPT-2 weights into a PyTorch
    Parameter and make sure its shape matches the target model parameter.

    left:
        Existing parameter from our GPTModel.

    right:
        Weight array from OpenAI GPT-2.
    """

    # Convert NumPy array to a torch tensor with the same dtype and device as the model.
    right = torch.as_tensor(right, dtype=left.dtype, device=left.device)

    # Shape mismatches usually mean the config does not match the checkpoint.
    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left: {left.shape}, Right: {right.shape}"
        )

    # clone().detach() avoids linking this parameter to any previous computation graph.
    return torch.nn.Parameter(right.clone().detach())


def load_weights_into_gpt(gpt: GPTModel, params: dict) -> None:
    """
    Copy downloaded OpenAI GPT-2 parameters into our GPTModel.

    The OpenAI GPT-2 checkpoint uses slightly different naming and tensor layout
    than our custom GPTModel, so some tensors need to be transposed or split.
    """

    # Token and position embeddings.
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    # A different block count would leave some layers uninitialized or index a
    # missing layer.
    if len(params["blocks"]) != len(gpt.trf_blocks):
        raise ValueError("Checkpoint layer count does not match the model.")

    # Load each transformer block.
    for b in range(len(params["blocks"])):
        # OpenAI GPT-2 stores query, key, and value weights together in one matrix.
        # We split them into three separate matrices for our model.
        q_w, k_w, v_w = np.split(
            params["blocks"][b]["attn"]["c_attn"]["w"],
            3,
            axis=-1,
        )

        # Our Linear layers expect shape [out_features, in_features],
        # so we transpose the downloaded GPT-2 weights.
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight,
            q_w.T,
        )
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight,
            k_w.T,
        )
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight,
            v_w.T,
        )

        # OpenAI GPT-2 also stores query/key/value biases together.
        q_b, k_b, v_b = np.split(
            params["blocks"][b]["attn"]["c_attn"]["b"],
            3,
            axis=-1,
        )

        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias,
            q_b,
        )
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias,
            k_b,
        )
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias,
            v_b,
        )

        # Attention output projection.
        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"],
        )

        # Feed-forward network first linear layer.
        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T,
        )
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"],
        )

        # Feed-forward network output projection.
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"],
        )

        # First layer norm in the transformer block.
        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params["blocks"][b]["ln_1"]["g"],
        )
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params["blocks"][b]["ln_1"]["b"],
        )

        # Second layer norm in the transformer block.
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params["blocks"][b]["ln_2"]["g"],
        )
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params["blocks"][b]["ln_2"]["b"],
        )

    # Final layer norm.
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])

    # GPT-2 ties the output head weights to the token embedding weights.
    # This means both layers share the same weight tensor.
    gpt.out_head.weight = gpt.tok_emb.weight
    # Record the weight-sharing setting in checkpoint metadata for future
    # reconstruction.
    gpt.cfg["tie_weights"] = True


def create_pretrained_gpt2(
    model_size: str = "124M",
    models_dir: str = "gpt2",
    device: str | torch.device = "cpu",
) -> tuple[GPTModel, dict]:
    """
    Download/load OpenAI GPT-2 weights and return a ready-to-use GPTModel.

    Returns:
        model:
            GPTModel with OpenAI GPT-2 weights loaded.

        config:
            The config dictionary used to create the model.
    """

    # Load the optional TensorFlow-backed downloader only when pretrained
    # initialization is actually requested.
    from gpt_download import download_and_load_gpt2

    print(f"Loading OpenAI GPT-2 {model_size} weights...")

    # Downloads the files only if they are not already present in models_dir.
    settings, params = download_and_load_gpt2(
        model_size=model_size,
        models_dir=models_dir,
    )

    # Build a model config that matches the downloaded GPT-2 checkpoint.
    config = build_gpt2_config(model_size)

    # Create our own model architecture.
    model = GPTModel(config)

    # Copy OpenAI weights into our model.
    load_weights_into_gpt(model, params)

    # Move model to CPU or GPU.
    model.to(device)

    # Use eval mode by default because this function is often used for generation.
    # In train.py, you can call model.train() before fine-tuning.
    model.eval()

    print(f"Loaded OpenAI GPT-2 {model_size} weights.")

    # Return the populated model and its architecture so training can choose a
    # compatible context length.
    return model, config
