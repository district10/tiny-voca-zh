# tiny-voca native core

This directory contains the C++17 inference core. It talks to an ONNX model
through the stable ONNX Runtime C API and loads the ONNX Runtime shared library
at runtime. The build only needs a C++ compiler and CMake. The vendored C API
header is MIT licensed by Microsoft.

## Build

From the repository root:

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native -j
ctest --test-dir build-native --output-on-failure
```

Set `TINY_VOCA_ONNXRUNTIME` or pass `--runtime` to the executables. The model
must be exported with `--external-noise`, for example:

```bash
python -m tiny_voca.export \
  --checkpoint runs/zh/inference.pt \
  --output runs/zh/inference.onnx \
  --external-noise
```

## API layers

- `include/tiny_voca.hpp` is the C++ API.
- `include/tiny_voca_c.h` is a C ABI. Returned buffers and errors are released
  with `tv_audio_free` and `tv_error_free`.
- `tiny-voca-native` is a token-level CLI.
- `tiny-voca-native-daemon` is a persistent Unix socket JSONL daemon.
- The nanobind module is optional and can be built with `pip install ./native`.

The native layer intentionally accepts phoneme token IDs. Text normalization and
Mandarin pinyin conversion stay outside the core, so an embedding application
can provide its own frontend without linking Python.

The repository's older `tiny_voca.InferenceEngine` remains available for text
input and PyTorch checkpoints. It is a compatibility layer, not a wrapper
around this native library.

## Native daemon protocol

Each request and response is one UTF-8 JSON object per line. `ping`, `info`, and
`close` mirror the Python daemon. A `speak` request has integer `tokens`, an
optional integer `stress` array, and optional `voice`, `speed`,
`pitch_shift`, `pitch_range`, and `seed` fields.

`voice` may be a numeric index or a name from the model metadata, such as
`ZH_F1` or `ZH_M1`.

```json
{"id":1,"action":"speak","tokens":[1,23,104,27,65,6,2],"seed":7}
```

The successful response contains `audio_format: "wav-f32"`, `sample_rate`,
`duration`, and base64 encoded `audio` bytes. The socket is mode `0600`.

