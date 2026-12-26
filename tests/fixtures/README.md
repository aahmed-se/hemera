# Interoperability samples

These small files contain only synthetic values. The test suite reads them without external Python packages.

- `mixed.arrow` is a PyArrow 27 IPC file with two identical record batches. It contains UTF-8, large UTF-8, FP32, int32, int64, uint8 and bit-packed Boolean columns. Exact values are asserted in `tests/test_io.py`.
- `nullable.arrow` is a PyArrow 27 IPC stream with one UTF-8 column containing "hi" and a null.
- `foreign.safetensors` was written by Safetensors 0.8.0. It contains two Boolean values, a 64-bit integer and one half-precision value.
