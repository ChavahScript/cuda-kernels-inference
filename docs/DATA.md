# Data

The kernels use only generated inputs (seeds in [TESTING.md](TESTING.md)). The only outside data is the Kokoro-82M text-to-speech model for [SPEC 9](SPEC.md#9-kokoro-82m-inference-cpu-against-gpu). It is downloaded on the GPU host into `models/` (git-ignored) and never committed.

## Kokoro-82M (ONNX)

| Item | Value |
|---|---|
| Model | Kokoro-82M v1.0, 82 M parameters, StyleTTS 2 style text-to-speech with an iSTFTNet vocoder, 24 kHz output |
| Original weights | Hugging Face `hexgrad/Kokoro-82M` |
| ONNX export used here | Hugging Face `onnx-community/Kokoro-82M-v1.0-ONNX` |
| License | Apache-2.0 (both repositories; the `license` field of both model cards read `apache-2.0` on 2026-12-02 through the Hugging Face API) |
| Revision | commit `1939ad2a8e416c0acfeecc08a694d14ef25f2231` of `onnx-community/Kokoro-82M-v1.0-ONNX`, the head at first download on 2026-12-02 (`hexgrad/Kokoro-82M` was at `f3ff357179…` the same day; only the ONNX repository is downloaded) |

Files (paths inside the Hugging Face repository; all four exist at the pinned revision):

| File | Use | Size | SHA-256 |
|---|---|---|---|
| `onnx/model.onnx` | fp32 model, the only model file timed | 325 532 232 | `8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb` |
| `voices/af_heart.bin` | voice style array, float32 `[510, 1, 256]` (522 240 bytes = 510·256·4, so the shape holds) | 522 240 | `d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b` |
| `tokenizer.json` | phoneme-to-id vocabulary (`model.vocab`, 115 entries) | 3 497 | `77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34` |
| `config.json` | only `{"model_type": "style_text_to_speech_2"}`; the vocabulary is read from `tokenizer.json`, the 24 000 Hz sample rate is the model's documented output rate | 44 | `df34b4f930b23447cd4dc410fabfb42eb3f24e803e6c3f97d618fb359380a36f` |

Download (GPU host only, written by the builder as `inference/fetch_model.sh`):

```sh
uv run hf download onnx-community/Kokoro-82M-v1.0-ONNX \
  onnx/model.onnx voices/af_heart.bin tokenizer.json config.json \
  --revision <commit> --local-dir models/kokoro
(cd models/kokoro && sha256sum onnx/model.onnx voices/af_heart.bin tokenizer.json config.json) > models/kokoro/SHA256SUMS
```

`inference/run.py` refuses to start if a file's SHA-256 differs from `inference/SHA256SUMS`, the committed copy of the table above (`inference/model.py: verify_files`).

## Graph interface (filled by the builder)

| Name | Kind | Dtype | Shape |
|---|---|---|---|
| `input_ids` | input | int64 | `[1, sequence_length]` |
| `style` | input | float32 | `[1, 256]` |
| `speed` | input | float32 | `[1]` |
| `waveform` | output | float32 | `[1, num_samples]` |

`Random*` operators in the graph (top level and subgraphs): none, found by `inference/model.py: graph_ops` with `onnx` 1.x; `results/inference-check.json` repeats the list. Rule A or B is decided by the measured CPU determinism, see `docs/INFERENCE.md`.

## Phonemes

`inference/texts.json` holds the three texts of SPEC 9 and, once generated, their phoneme strings, produced by `inference/g2p.py` with `misaki[en]` version 0.9.4 (American English, espeak fallback loaded from `espeakng-loader` 0.2.4). The phoneme strings are committed, so every later run uses the same tokens without G2P.
