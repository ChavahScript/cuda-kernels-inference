# Data

The kernels use only generated inputs (seeds in [TESTING.md](TESTING.md)). The outside data is the Kokoro-82M text-to-speech model for [SPEC 9](SPEC.md#9-kokoro-82m-inference-cpu-against-gpu) and, since 2026-12-13, two Nemotron Nano 2 checkpoints, Qwen3-8B's configuration and tokenizer, and the GSM8K test set for [SPEC 16](SPEC.md#16-nemotron-nano-2-on-the-l4-speed-fp8-accuracy-and-cache-memory). They are downloaded on the GPU host (into `models/`, or `~/work/models/` linked as `models/llm`; git-ignored) and never committed.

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

## Nemotron Nano 2, Qwen3-8B and GSM8K (SPEC 16)

Downloaded on the GPU host on 2026-12-14 UTC (2026-12-13 in the owner's time zone) by `llm/fetch.sh`, anonymously (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`; none of the three repositories is gated), into `~/work/models/<directory>`, which the code reads as `models/llm/<directory>`. `llm/SHA256SUMS` holds the SHA-256 of every file (70 files); the hashes of the weight shards were compared with the LFS hashes that the Hugging Face API lists for each pinned revision: 7 of 7, 11 of 11 and 1 of 1 equal.

| Directory | Source | Revision | License | Files | Size |
|---|---|---|---|---|---|
| `nemotron-nano-9b-v2` | Hugging Face `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `6533e8de2c68e4536bf7c411d7a3ce5734111476` (head on 2026-12-13, last modified 2026-03-05) | NVIDIA Open Model License | all 22 files of the revision; weights in 4 BF16 safetensors shards | 17 794 616 647 bytes |
| `nemotron-nano-9b-v2-fp8` | Hugging Face `nvidia/NVIDIA-Nemotron-Nano-9B-v2-FP8` | `8bc5eece2eb5514c4bca7f2ec655b91eb554f4c0` (head on 2026-12-13, last modified 2026-01-08) | NVIDIA Open Model License | all 37 files; ModelOpt FP8 (`hf_quant_config.json`), weights in 3 shards of data and 7 empty ones of 40 bytes | 10 302 627 942 bytes |
| `qwen3-8b` | Hugging Face `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` (head on 2026-12-13, last modified 2025-07-26) | Apache-2.0 | `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `model.safetensors.index.json`, `LICENSE`, `README.md`; not the five weight shards (16.4 GB): SPEC 16 says why | 15 942 920 bytes for these files |
| `gsm8k` | GitHub `openai/grade-school-math`, `grade_school_math/data/test.jsonl` and `LICENSE` | commit `3101c7d5072418e28b9008a6636bde82a006892c` (head on 2026-12-13, 2021-11-19) | MIT | `test.jsonl`, 1319 lines, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` | 749 738 bytes |

Key files (all in `llm/SHA256SUMS`):

| File | SHA-256 |
|---|---|
| `nemotron-nano-9b-v2/config.json` | `642dc554a725ea216be55c3018d0a6f3dc9963b24779c3cc97f5a0ea21e9dcc3` |
| `nemotron-nano-9b-v2/model-00001-of-00004.safetensors` | `fca4d01f61c81b279e8adfac2f947fe9518b9ed0b5a41a72199aa68b61666a23` |
| `nemotron-nano-9b-v2/model-00002-of-00004.safetensors` | `57cd13bbc8b1d3795ab9c1609c55b25ead2f88bbd9c2e9fd978e60a3a73f7981` |
| `nemotron-nano-9b-v2/model-00003-of-00004.safetensors` | `bb2ead0334c209dde90e8d0ce9ce5dac8a693626bf6d37614832cb678acb88db` |
| `nemotron-nano-9b-v2/model-00004-of-00004.safetensors` | `85d28ad854fdaa954b57c69779ca1c125347d34d1d2259aaa5790ca1ebd9fd95` |
| `nemotron-nano-9b-v2/tokenizer_config.json` | `a3e4d48a0f8b4ce6fd746464199299cbdefe6ee202e34048940da2d9838a9aa6` |
| `nemotron-nano-9b-v2-fp8/config.json` | `fd99da9f62cb950ebd3766c29fd27a09f2543af915ce0b55b9b18e787519fcd1` |
| `nemotron-nano-9b-v2-fp8/hf_quant_config.json` | `3de0866ff58ba5f0b90dd1fc4fa4a9439886261d18fd799910c0dfc20f49eb4a` |
| `nemotron-nano-9b-v2-fp8/model-00001-of-00010.safetensors` | `372cf29ea70cc082e6981518a576161db835800d5333590258d9f008a13965f4` |
| `nemotron-nano-9b-v2-fp8/model-00002-of-00010.safetensors` | `a99c4d759dd69943155847dc22aed5561e26d49647026c1ccb75044d79a3b220` |
| `nemotron-nano-9b-v2-fp8/model-00003-of-00010.safetensors` | `5475758e3b7ee6eb60d9f7e077864b431507a75d47042b94287f74356be2ab22` |
| `qwen3-8b/config.json` | `f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30` |
| `qwen3-8b/tokenizer.json` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `gsm8k/test.jsonl` | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |

The two Nemotron checkpoints have the same `tokenizer.json` and `generation_config.json`, and their `tokenizer_config.json` files hold the same keys and values, chat template included (the FP8 file has one more byte at its end). Their `config.json` files differ in `auto_map` and in one key, `expand: 2`, that the FP8 file adds; vLLM sizes the Mamba layers from `mamba_num_heads` and `mamba_head_dim`, which are the same in both. The Nemotron model card lists GSM8K among the model's training data (SPEC 16, Q2).
