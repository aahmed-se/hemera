# Train and use a causal decoder

[Mini-GPT walkthrough](../mini_gpt/) · [Python trainer](../mini_gpt/train.py) · [Blood example](../examples/native/language.blood) · [Test results](CHECKS.md)

For an offline example with data and a trained checkpoint, run `make mini-gpt` in the checkout. The [starter](../mini_gpt/) uses the same trainer as `examples.train_lm`. The latter defaults to repeating colors and writes a checkpoint only when requested.

## Run on your own text

The Python command reads a local UTF-8 file directly. The default model needs at least 25 bytes of training data. It trains on uniformly sampled windows and keeps the raw file on disk. No tokenizer downloads or network services are required.

```sh
python3 -m examples.train_lm --text corpus.txt --epochs 3 --checkpoint run.json --prompt "Once "
python3 -m examples.train_lm --text corpus.txt --resume --checkpoint run.json --epochs 2
python3 -m examples.train_lm --resume --checkpoint run.json --epochs 0 --prompt "Once " --temperature 0.7
```

The last command only generates. Use a new checkpoint filename for a new run. Each epoch is 20 updates. Each update accumulates two equally sized microbatches, clips their combined gradient, then runs AdamW. With the default batch of two 24-token sequences, an epoch processes 1,920 target tokens per worker. The printed loss is a training average. Reserve separate text to assess generalization.

The model uses decoder blocks with pre-normalization, rotary positions on adjacent feature pairs, causal grouped-query attention, SwiGLU feed-forward layers and residual dropout. The embedding table is also the output projection by default. Tied weights receive gradients from both uses and are updated once. For separate weights, use `tie_embeddings=False` in Python.

## Python 3.15 API

```python
import hemera as hm
from hemera import nn

hm.manual_seed(7)
cfg = nn.DecoderConfig(vocab_size=256, context_length=24, width=32, layers=2,
                       heads=4, kv_heads=2, hidden=64, dropout=0.05)
data = hm.ByteCorpus(b"red green blue " * 80, context_length=24, batch_size=2, seed=13)
model = nn.CausalLM(cfg).train()
optimizer = hm.optim.AdamW(model.parameters(), lr=0.008, betas=(0.9, 0.95))
for step in range(60):
    optimizer.zero_grad()
    for micro in range(2):
        inputs, targets = data.batch(2 * step + micro)
        loss = model.loss(inputs, targets) / 2
        loss.backward()
    norm = nn.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

prompt = hm.ByteTokenizer.encode("red ")
result = model.generate(prompt, 32, temperature=0.0)
print(hm.ByteTokenizer.decode(result))
```

For a file, pass a path as the first `ByteCorpus` argument. Raw bytes are also accepted. `ByteTokenizer` maps UTF-8 bytes to IDs 0–255. Decoding replaces malformed byte sequences, which can occur at generation boundaries. For an external tokenizer, set `vocab_size` to its vocabulary size and supply your own ID tensors.

### Dimensions and masks

- Inputs and targets have shape [batch, time]. ID values must be integers in the vocabulary. A target of `-100` skips that position. At least one target in the batch must be valid.
- Targets must already be shifted one token ahead. For the text `abcd`, feed `abc` and target `bcd`. The batch sampler does this automatically.
- The optional `key_padding_mask` has shape [batch, time]. One excludes the key, zero keeps it. Separately mark padded targets with `-100`. Fully masked attention rows return zero probabilities. Causal masking is always enabled in the decoder.
- The hidden width must divide evenly across query heads. Each head width must be even. Query heads must divide into equal groups of KV heads. Set `kv_heads=heads` for ordinary multi-head attention or `kv_heads=1` for multi-query attention.
- Logits have shape [batch, time, vocabulary]. `nn.token_cross_entropy` computes a stable mean over valid targets without generating dense one-hot labels. For unequal numbers of valid targets per microbatch, weight each mean by its valid-token count divided by the total valid count.
- `loss.backward_and_item()` returns the loss and accumulates gradients with one forward evaluation. `nn.clip_grad_norm_` returns the joint L2 norm before clipping and rejects non-finite gradients.

### Checkpoints and generation

`hm.save_checkpoint(path, model, optimizer, epoch=next_epoch)` saves decoder settings, model weights, AdamW moments and steps, hyperparameters, and Hemera's random state. `hm.load_checkpoint(path, model, optimizer)` validates configuration and returns the saved epoch. Use the same input corpus, sampling seed, batch size and schedule. Resume at epoch boundaries. The JSON format favors portability and becomes expensive for large models.

`model.generate(prompt_ids, max_new_tokens, temperature=0, top_k=None, seed=None, eos_id=None)` returns the prompt plus generated IDs. Temperature zero uses greedy decoding. A positive temperature samples using a local random generator. Generation temporarily disables training behavior, restores the original modes, and recomputes the last context window each step. There is no incremental KV cache.

## Native Blood

The [native program](../examples/native/language.blood) uses a fresh tape and binding for each update. Pass a fresh training seed to `BoundLM.forward` for dropout, or omit it for evaluation. `Tape.token_loss`, `BoundLM.clip_grad_norm` and `Optimizer.step_lm` implement training. Native models use tied embeddings. Model-only JSON from `CausalLM.state_dict().encode()` and `hm.save(model.state_dict(), path)` can be exchanged for the same architecture. The full training snapshot, byte sampler and generation helper are Python features.

## Precision and parallelism

```sh
python3 -m examples.train_lm --precision float16 --world-size 2 --checkpoint parallel.json
python3 -m examples.train_lm --precision float16 --world-size 2 --checkpoint parallel.json --resume
```

Add `--backend metal` to both commands for Apple GPU matrix kernels. Use `--backend nvidia` for NVIDIA Vulkan and set the number of workers to the number of selected GPUs. The default backend is the CPU reference. For exact resume, keep worker count, precision, backend and corpus unchanged. The checkpoint stores the model and optimizer, while the command line sets the execution options. See the [execution guide](execution.md) for details.

## Practical limits

Check `hm.available_backends()` before adding `--backend metal`, `--backend nvidia` or `--backend accelerate`. Matrix products use the selected backend. All other operations, including normalization, positional rotations and optimization, execute on the CPU. Tiny models may be faster on the CPU.

Estimate the largest tensors before increasing size. For batch B, length T and vocabulary V, logits contain B × T × V values. Streaming attention keeps one T-element score row per active kernel and recomputes it in the backward pass. Dense attention or requesting full weights still materializes B × H × T² entries for H heads. Each tensor must fit the 16,777,216-element limit. The tape also holds intermediate activations and gradients, and AdamW stores two moment buffers per weight. This implementation is suitable for small experiments with modern decoder architecture. It cannot pretrain a billion-parameter model.
