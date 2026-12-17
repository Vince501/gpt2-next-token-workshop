# GPT-2 Next-Token Workshop

A portable workshop adaptation of my Business Artificial Intelligence Apps coursework. It demonstrates tokenization, causal language modeling, training loss and text generation using PyTorch and Hugging Face Transformers.

## Run

Create a Python virtual environment, install the dependencies and run the demo.

~~~sh
python -m pip install -r requirements.txt
python train_demo.py
~~~

The default trains a small randomly initialized GPT-2 architecture. To fine-tune the pretrained GPT-2 small model instead, run

~~~sh
python train_demo.py --pretrained --steps 20
~~~

The first run downloads the GPT-2 tokenizer and, for fine-tuning, model weights from Hugging Face. CPU training may be slow. A CUDA GPU is used when available.

## Data and interpretation

The Federalist Papers essays 1–16 form the training text and essays 17–20 form the validation text. The source is the public-domain historical collection supplied with the coursework. Validation perplexity is computed on a small sample of blocks. Short runs demonstrate the mechanics and do not establish model quality.

## References

- [Hugging Face GPT-2 documentation](https://huggingface.co/docs/transformers/en/model_doc/gpt2)
- [GPT-2 model](https://huggingface.co/openai-community/gpt2)
