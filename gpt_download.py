# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
# Modified for this project: portable URLs, atomic downloads, error handling
# and explanatory documentation.


"""Download and read the original OpenAI GPT-2 TensorFlow checkpoints.

This utility retrieves the files for a selected GPT-2 model size, using a
backup source if the primary download fails. It converts named TensorFlow
variables into a nested dictionary of NumPy arrays. The separate
pretrained_gpt2.py module maps these arrays into the custom PyTorch model.
"""

import os

import requests
import json
import numpy as np


def download_and_load_gpt2(model_size, models_dir):
    # Import TensorFlow only for checkpoint reading so other project workflows
    # do not require it.
    import tensorflow as tf

    # Validate model size
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    # Each model size has a separate local directory and a corresponding remote
    # path.
    # Define paths
    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    backup_base_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"
    # The checkpoint metadata, tensor files and tokenizer resources are
    # retrieved as a group.
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe"
    ]

    # Download files
    os.makedirs(model_dir, exist_ok=True)
    # Build portable URL strings with forward slashes while using platform-
    # native paths for local files.
    for filename in filenames:
        file_url = f"{base_url}/{model_size}/{filename}"
        backup_url = f"{backup_base_url}/{model_size}/{filename}"
        file_path = os.path.join(model_dir, filename)
        download_file(file_url, file_path, backup_url)

    # Load settings and params
    # Resolve the TensorFlow checkpoint prefix, which can refer to multiple
    # physical files.
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    if tf_ckpt_path is None:
        raise FileNotFoundError(f"No TensorFlow checkpoint in {model_dir}")
    # Read architecture metadata to determine how many transformer block
    # dictionaries to allocate.
    with open(os.path.join(model_dir, "hparams.json"), "r", encoding="utf-8") as f:
        settings = json.load(f)
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def download_file(url, destination, backup_url=None):
    """Download atomically; retry the mirror only for network/transfer errors."""
    # Load the optional progress-bar library only when a download is requested.
    from tqdm import tqdm

    # Use a separate temporary file so an interrupted transfer does not replace
    # an existing checkpoint.
    destination = os.fspath(destination)
    temporary = destination + ".tmp"

    # Perform one transfer attempt; the outer function handles network failures
    # and mirror fallback.
    def attempt(download_url):
        with requests.get(download_url, stream=True, timeout=60) as response:
            # Treat unsuccessful HTTP responses as errors rather than saving an
            # error page as a model file.
            response.raise_for_status()
            # Content-Length applies to wire bytes, not decoded gzip data.
            size = int(response.headers.get("Content-Length", 0)) if not response.headers.get("Content-Encoding") else 0
            # Skip a matching local file when the server advertises an expected
            # uncompressed size.
            if size and os.path.exists(destination) and os.path.getsize(destination) == size:
                print(f"File already exists and is up-to-date: {destination}")
                return
            # Track bytes actually received, then validate them before
            # installing the file.
            written = 0
            try:
                with tqdm(total=size or None, unit="iB", unit_scale=True, desc=os.path.basename(download_url)) as progress:
                    with open(temporary, "wb") as file:
                        # Stream chunks to disk to avoid keeping the entire
                        # checkpoint in memory.
                        for chunk in response.iter_content(chunk_size=64 * 1024):
                            if chunk:
                                file.write(chunk)
                                written += len(chunk)
                                progress.update(len(chunk))
                # Reject empty or visibly truncated downloads.
                if not written or (size and written != size):
                    raise requests.exceptions.RequestException("Incomplete download")
                # Only publish the completed download; replacement on the same
                # filesystem is atomic.
                os.replace(temporary, destination)
            # Clean up the temporary file on both success and failure.
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    try:
        attempt(url)
    # Retry a network or transfer error against the mirror. Local filesystem
    # errors propagate to the caller.
    except requests.exceptions.RequestException:
        if backup_url is None:
            raise
        print(f"Primary URL failed. Attempting backup URL: {backup_url}")
        attempt(backup_url)


# Transform flat checkpoint variable names into nested dictionaries for the
# PyTorch weight mapper.
def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    import tensorflow as tf

    # Initialize parameters dictionary with empty blocks for each layer
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    # Iterate over each variable in the checkpoint
    for name, _ in tf.train.list_variables(ckpt_path):
        # Load the variable and remove singleton dimensions
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))

        # Process the variable name to extract relevant parts
        variable_name_parts = name.split("/")[1:]  # Skip the 'model/' prefix

        # Identify the target dictionary for the variable
        target_dict = params
        # Names such as model/h0/attn/c_attn/w belong to a particular
        # transformer block.
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        # Recursively access or create nested dictionaries
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        # Assign the variable array to the last key
        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    # Return raw arrays without PyTorch-specific transpositions; the mapper is
    # responsible for tensor layout.
    return params
