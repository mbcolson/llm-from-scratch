# Attribution and licensing

This is an educational GPT-style implementation, based on the learning project supplied by Michael Colson.

- Sebastian Raschka, [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) and its [companion source repository](https://github.com/rasbt/LLMs-from-scratch). The supplied `gpt_download.py` explicitly credits Raschka and is licensed under Apache 2.0; its original notice is retained, and `LICENSE.txt` reproduces the license. Modified for this project: portable URLs, atomic downloads, and explicit download failure handling.
- OpenAI, [GPT-2](https://github.com/openai/gpt-2), for the pretrained model parameters and architecture. Weights are downloaded on demand rather than distributed with this project. They remain subject to their upstream terms.
- Edith Wharton, *The Verdict*, a public-domain literary text in the United States, supplied in the original project and also available in Raschka's companion repository.
- The optional instruction-generation script loads a separate pretrained model via Hugging Face Transformers; it is not part of the custom GPT implementation.

The included Apache license applies to the Apache-licensed upstream code, not an assertion of ownership or blanket licensing of all files. Before making this repository public, verify the provenance/permissions of the remaining code and any third-party content, preserve all applicable upstream notices, and choose a license for your own contributions.
