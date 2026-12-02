# Data

The kernels use only generated inputs (seeds in [TESTING.md](TESTING.md)). The only outside data is the Kokoro-82M text-to-speech model for [SPEC 9](SPEC.md#9-kokoro-82m-inference-cpu-against-gpu). It is downloaded on the GPU host into `models/` (git-ignored) and never committed.

## Kokoro-82M (ONNX)

| Item | Value |
|---|---|
| Model | Kokoro-82M v1.0, 82 M parameters, StyleTTS 2 style text-to-speech with an iSTFTNet vocoder, 24 kHz output |
| Original weights | Hugging Face `hexgrad/Kokoro-82M` |
| ONNX export used here | Hugging Face `onnx-community/Kokoro-82M-v1.0-ONNX` |
| License | Apache-2.0 (both repositories; `CHECK:` the `license` field of each model card at download time and write it here) |
| Revision | commit `[X]` of `onnx-community/Kokoro-82M-v1.0-ONNX`, pinned at first download |

Files (paths inside the Hugging Face repository; `CHECK:` each exists at the pinned revision):

| File | Use | Size | SHA-256 |
|---|---|---|---|
| `onnx/model.onnx` | fp32 model, the only model file timed | `[X]` | `[X]` |
| `voices/af_heart.bin` | voice style array, float32 `[510, 1, 256]` (`CHECK:`) | `[X]` | `[X]` |
| `tokenizer.json` | phoneme-to-id vocabulary | `[X]` | `[X]` |
| `config.json` | model configuration (vocabulary, sample rate) | `[X]` | `[X]` |

Download (GPU host only, written by the builder as `inference/fetch_model.sh`):

```sh
uv run hf download onnx-community/Kokoro-82M-v1.0-ONNX \
  onnx/model.onnx voices/af_heart.bin tokenizer.json config.json \
  --revision <commit> --local-dir models/kokoro
(cd models/kokoro && sha256sum onnx/model.onnx voices/af_heart.bin tokenizer.json config.json) > models/kokoro/SHA256SUMS
```

`inference/run.py` refuses to start if a file's SHA-256 differs from the table above once the table is filled.

## Graph interface (filled by the builder)

| Name | Kind | Dtype | Shape |
|---|---|---|---|
| `[X]` (expected `input_ids`) | input | `[X]` (expected int64) | `[X]` (expected `[1, L]`) |
| `[X]` (expected `style`) | input | `[X]` (expected float32) | `[X]` (expected `[1, 256]`) |
| `[X]` (expected `speed`) | input | `[X]` (expected float32) | `[X]` (expected `[1]`) |
| `[X]` (expected `waveform`) | output | `[X]` (expected float32) | `[X]` |

`Random*` operators in the graph: `[X]` (decides rule A or B of SPEC 9).

## Phonemes

`inference/texts.json` holds the three texts of SPEC 9 and, once generated, their phoneme strings, produced by `inference/g2p.py` with `misaki[en]` version `[X]`. The phoneme strings are committed, so every later run uses the same tokens without G2P.
