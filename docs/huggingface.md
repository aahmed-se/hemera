# Hemera v0.40 proposal · Hugging Face compatibility

**Status as of v0.38** — planned. Hemera can read named SafeTensors and serve its own dense checkpoints. There is no Hugging Face model loader yet. HTTP client compatibility in v0.36 is independent of checkpoint compatibility.

## First target

Load a small local Llama-style dense decoder directory with a supported tokenizer and standard, unscaled rotary embeddings. Agree on one reproducible checkpoint fixture and compare deterministic execution with a separate Transformers process. Keep Hemera itself in Python and Blood. The comparison tools can live in a separate development environment.

A proposed `from_pretrained(path)` would return a model and matching tokenizer. The first version should work offline with explicit local paths. It should report unsupported configurations at load time, before allocating a full model. No remote Python code or implicit model downloads are needed.

## Work to complete

| Area | What Hemera has | Next implementation |
|---|---|---|
| Configuration | Decoder dimensions, grouped-query attention, SwiGLU, RMSNorm and RoPE | Map the [Transformers configuration](https://huggingface.co/docs/transformers/en/models) into explicit Hemera fields. Check epsilon, head dimensions, positional scaling and embedding tying. |
| Weights | Named FP32, FP16 and BF16 SafeTensors and memory mapping | Resolve single files and sharded indexes, translate parameter names, validate shapes and dtypes, detect missing and unexpected keys and preserve shared weights. |
| Large tensors | A 16,777,216-element limit per tensor | Add row-block storage or larger native tensor support, including embedding lookup and vocabulary projection. Splitting files alone cannot increase the logical tensor limit. |
| Tokenizer | UTF-8 bytes and Hemera's own BPE merge format | Implement one documented tokenizer subset, including normalization, token splitting, special IDs, BOS/EOS and exact decoding. Verify IDs before comparing logits. |
| Chat | A simple local role prefix | Apply the supported model's [chat template](https://huggingface.co/docs/transformers/en/chat_templating) and special tokens exactly. Check the rendered prompt bytes and token IDs. |
| Serving | CPU and GPU paged decoders with tied weights | Support untied output heads where required, propagate EOS handling and test the same model through direct and HTTP generation. |

A 32,000-token vocabulary with a width of 2,048 needs 65,536,000 elements for one embedding matrix. That exceeds the current limit by a factor of 3.91. The initial fixture can fit under the limit. Larger model support needs separate storage and kernel work.

## One conversion checked

Hemera rotates adjacent feature pairs. The [Transformers Llama implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) pairs the two halves of each head. For standard RoPE, interleave the first and second halves of the query and key rows within each head before applying the Hemera rotation. Leave the value projection unchanged.

A local test used 24 positions, head widths 8, 16, 32 and 64, base 10,000 and 2,880 scalar outputs. The largest absolute error fell from 2.36 without conversion to 3.99e-7 after interleaving. This isolated check compares the Blood rotation to a Python split-half reference. Full model and tokenizer parity have not been tested.

## Acceptance checks

1. Import a local fixture from one file and a sharded directory. Verify every required tensor and special token. Reject unsupported configuration or missing data with a useful error.
2. Compare token IDs for whitespace, punctuation, code, multilingual text, emoji and chat turns. Require exact matches.
3. Compare FP32 prefill and cached decode logits at multiple sequence lengths. Record maximum errors and compare greedy token sequences.
4. Run the same prompts via the v0.36 server. Check streaming, early stopping, cancellation and page reclamation.
5. Report peak memory, time to first token and tokens per second for the tested checkpoint. Publish a compatibility matrix for validated architectures, tokenizers and precisions.
