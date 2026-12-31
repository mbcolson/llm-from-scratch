"""Optional inference demo using an externally pretrained instruction model.

Unlike the custom GPT implementation, this script delegates tokenization,
model construction and generation to Hugging Face Transformers. It formats a
user prompt with the selected model's chat template and prints only the
generated answer. It is a separate comparison workflow, not a training or
fine-tuning stage of the main project.
"""

import argparse
import torch
# These auto classes choose the tokenizer and causal language model appropriate
# for the checkpoint identifier.
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    # Expose the model name and generation settings as command-line arguments.
    parser = argparse.ArgumentParser()
    # Use a small instruction-tuned model by default; callers may select
    # another compatible model.
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Instruction-tuned model checkpoint from Hugging Face",
    )
    # The required prompt is treated as a user message rather than raw
    # continuation text.
    parser.add_argument(
        "--prompt",
        required=True,
        help="Question or instruction to answer",
    )
    # Set a generation limit independently of the prompt length.
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=120,
    )
    # Positive temperature controls the sharpness of the sampling distribution.
    # Zero selects greedy decoding.
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
    )
    # Nucleus sampling limits candidates by cumulative probability rather than
    # a fixed token count.
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
    )
    args = parser.parse_args()

    # Reject invalid decoding settings before loading or downloading a
    # potentially large model.
    if args.max_new_tokens <= 0 or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Require positive max-new-tokens, non-negative temperature and 0 < top-p <= 1.")
    # Prefer an available CUDA GPU, otherwise use CPU inference.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    # Load the matching tokenizer so its vocabulary and special tokens agree
    # with the model.
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Use float32 on CPU and float16 on CUDA to reduce GPU memory consumption.
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32 if device == "cpu" else torch.float16,
    ).to(device)

    # Represent the prompt in the chat format expected by instruction-tuned
    # tokenizers.
    messages = [
        {
            "role": "user",
            "content": args.prompt,
        }
    ]

    # Insert the model-specific role markers and the assistant-generation
    # prefix.
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Convert the formatted prompt to PyTorch tensors on the same device as the
    # model.
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

    # Disable training behavior such as dropout and select greedy or stochastic
    # decoding.
    model.eval()
    sampling = {"do_sample": False} if args.temperature == 0 else {
        "do_sample": True, "temperature": args.temperature, "top_p": args.top_p
    }
    # Inference needs no gradient graph, so run generation with gradient
    # tracking disabled.
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            **sampling,
            # A repetition penalty discourages some repeated tokens; use EOS as
            # the padding ID.
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Remove the input tokens from the full sequence returned by Hugging Face.
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    # Decode only the generated continuation and omit special chat markers.
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(answer.strip())


# Keep imports side-effect free; launch the demonstration only when run as a
# script.
if __name__ == "__main__":
    main()
