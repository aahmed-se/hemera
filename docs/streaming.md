# Streaming language model training

Build the 0.12 development checkout with `make inplace`. The example uses the bundled training text, two sequences per update, 24 positions and up to 320 vocabulary entries.

```sh
python3 -m mini_gpt.stream --out runs/stream --steps 20
python3 -m mini_gpt.score_stream runs/stream
python3 -m mini_gpt.stream --out runs/reuse --arrow runs/stream/corpus.arrow --steps 100
```

The first training run converts one line per document to Arrow. The scoring command compares the trained model with its initialization on the bundled validation text. It excludes masked positions. The last command starts a fresh model using the existing Arrow file. Both training runs write `tokenizer.json` and `model.safetensors` and compare greedy generation before and after loading them. Use a new output directory for each run. The shipped byte-level demo weights and evaluation command use a different vocabulary.

## Read and write documents

```python
import hemera as hm

with open("mini_gpt/train.txt", encoding="utf-8", newline="") as lines:
    hm.arrow.write_text("training.arrow", lines, batch_size=64)
docs = hm.arrow.iter_text("training.arrow")
tokenizer = hm.BPETokenizer.train(docs, vocab_size=320, max_bytes=262144)
tokenizer.save("tokenizer.json")
assert tokenizer.decode(tokenizer.encode("你好 🌍")) == "你好 🌍"
```

The [Blood Arrow package](https://github.com/anomalyco/blood/tree/v0.0.22/pkg/arrow) handles [Arrow IPC](https://arrow.apache.org/docs/format/Columnar.html#serialization-and-interprocess-communication-ipc). The writer accepts one UTF-8 column and emits an uncompressed stream. The reader accepts uncompressed, flat IPC files and streams on disk. Select columns by name and avoid nulls in the selected data. Compressed, nested and dictionary-encoded datasets are outside this reader's scope.

For a file with token and score columns, use `hm.arrow.iter_batches(path, columns=["token", "score"])`. Each nonempty record batch yields a dictionary. FP32, int32, int64 and uint8 tensors borrow a private file mapping. Each tensor keeps its mapping alive. Use `copy=True` for independent values. Boolean columns require unpacking and reject `copy=False`. UTF-8 and large UTF-8 columns decode to tuples. Use `iter_text` for one string at a time. Keep the underlying file unchanged while views are live.

## Prepare batches

```python
batches = hm.StreamingDataset.from_arrow(
    "training.arrow", column="text", tokenizer=tokenizer,
    batch_size=2, context_length=24, shuffle_buffer=64, seed=7, prefetch=2,
)
config = hm.nn.DecoderConfig(vocab_size=tokenizer.vocab_size, context_length=24)
model = hm.nn.CausalLM(config)
opt = hm.optim.AdamW(model.parameters(), lr=0.001)
for inputs, targets in batches:
    opt.zero_grad()
    loss = model.loss(inputs, targets).backward_and_item()
    hm.nn.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

- The tokenizer counts pairs within each document over a bounded UTF-8 prefix. It chooses the smallest pair of token IDs on ties. IDs 0 through 255 are bytes. Training can stop below the requested size, so use the learned `vocab_size`. Encoding applies the ranked pairs in Blood. This small trainer rescans the sample per merge and uses Hemera's own JSON format.
- `from_text(path, ...)` preserves line endings. For other sources pass a function that returns a fresh iterable of strings to `hm.StreamingDataset`. Each document is tokenized separately in memory. Bound individual document sizes and IPC batches when preparing a large corpus.
- Both tensors have int32 storage and shape `[batch, context]`. The next window begins with the last target of its predecessor. The last window of each document uses zero input padding and ignored targets of `-100`. Documents with fewer than two tokens contribute no pairs.
- Iteration advances the epoch. Use `set_epoch(n)` for a deterministic replay. All ranks must use the same seed, epoch and source order. Windows are shuffled in a bounded buffer before assigning them round-robin to ranks. Use `rank=i, world_size=n, drop_last=True` for equal steps in synchronous training. Each rank scans the source independently.
- Prefetch defaults to zero. Positive values bound queued batches in a background thread. The shuffle buffer counts windows. A worker can hold one additional batch.

## Save and restore

```python
hm.save_safetensors(model.state_dict(), "weights.safetensors",
                    metadata={"tokenizer": "tokenizer.json"})
restored = hm.nn.CausalLM(config)
restored.load_state_dict(hm.load_safetensors("weights.safetensors"))
```

[Safetensors](https://github.com/huggingface/safetensors#format) stores named weights. Python supports all seven Hemera storage types, including rank-zero scalars, on little-endian hosts. The usual tensor limits apply, including positive extents and 16,777,216 elements per tensor. Read selected names with `names=["embedding.weight"]`. By default tensors retain a read-only mapping. Pass `copy=True` to own them. `hm.safetensors_metadata(path)` reads string metadata. Generic `hm.save` and `hm.load` dispatch by the `.safetensors` suffix and the latter returns copies. For resume with optimizer, epoch and RNG state, keep using `hm.save_checkpoint` and `hm.load_checkpoint` with JSON.

## Native Blood

The [native language model](../examples/native/language.blood) uses `checkpoint.to_safetensors()?` and `hemera.Checkpoint.from_safetensors(bytes.view_of())?` for its finite FP32 model parameters. Run `blood run hemera.language.main --release` for a training and reload example.

[Native I/O tests](../tests/native/io_tests.blood) show how to write a UTF-8 batch with `text_ipc`, borrow column spans with `ipc_layout` and encode bytes with `bpe_encode`. Start the IPC cursor at zero and pass back the returned cursor until there is no batch. Keep the original bytes alive when using its offsets. BPE merges use a flat sequence of left and right IDs. Supply one output slot per input byte and use the returned prefix length.
