# Kokoro-82M inference: notes

What was done for [SPEC 9](SPEC.md#9-kokoro-82m-inference-cpu-against-gpu), what the files do, and what the results say. Every number below is in a committed results file named next to it.

## How to reproduce (GPU host, repository copied with rsync)

```sh
# once: uv itself is installed with pip (`pip install --user uv`); the model is fetched and hashed
inference/fetch_model.sh                       # writes models/kokoro/SHA256SUMS (git-ignored)
uv run --group inference --with "misaki[en]" python -m inference.g2p   # phonemes into texts.json

# timed runs, one at a time (CK_GIT = short commit of the Mac repository)
flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run --provider cpu       --out results/inference-cpu.json
flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run --provider cuda      --out results/inference-cuda.json
flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run --provider cuda-fp32 --out results/inference-cuda-fp32.json
flock /tmp/gpu-timing.lock uv run --group inference python -m inference.run --provider trt       --out results/inference-trt.json   # needs TensorRT, see below

uv run --group inference python -m inference.check --out results/inference-check.json
flock /tmp/gpu-timing.lock uv run --group inference python -m inference.sensitivity --out results/inference-sensitivity.json

# on the Mac
uv run --no-project --python 3.13 scripts/results.py --write README.md
```

`inference/run.py` refuses to start if a model file differs from `inference/SHA256SUMS`.

## What each file does

| File | Job |
|---|---|
| `inference/metrics.py` | Pure functions: sentence split, tokenisation with padding, RTF, audio seconds per second, dollars per audio hour, median/min/max, parser for ONNX Runtime's node-placement log. No I/O; tested in `tests/py/test_inference_metrics.py`. |
| `inference/model.py` | Everything that touches the model directory or ONNX Runtime: hash check, vocabulary from `tokenizer.json`, voice array, the provider lists, session options, the graph operator scan, GPU clocks. |
| `inference/fetch_model.sh` | Downloads the four files at a pinned revision and writes their SHA-256. |
| `inference/g2p.py` | Text to phonemes, once, with `misaki[en]`; writes `inference/texts.json`. |
| `inference/run.py` | The timing loop of SPEC 9: session once, 3 untimed passes, 10 timed passes, one model call per sentence. Keeps the waveforms of the first two timed passes in `inference/out/` (git-ignored) for the check. |
| `inference/check.py` | Determinism of the CPU run, then SNR (rule A) or log-mel distance (rule B) of each GPU provider against the CPU waveform. Pure parts tested in `tests/py/test_inference_check.py`. |
| `inference/sensitivity.py` | Yardstick for the check: two further CPU runs that differ from the reference only in arithmetic order. |

One sentence is one model call. `inference/run.py` times `session.run` on numpy inputs already prepared, so host-to-device and device-to-host copies are inside the time (SPEC 9). The first call of a text's first sentence is the time to first audio.

## Results

All rows are the `long` text (8 sentences, 34.975 s of audio), medians of 10 timed passes. Source files in the last column. The table in README is generated from the same files.

| Provider | Time to first audio (ms) | RTF | Audio s per wall s | $ per audio hour | Output check | File |
|---|---|---|---|---|---|---|
| `cpu` (4 vCPUs) | 1408.5 | 0.377 | 2.65 | 0.3033 | reference | `results/inference-cpu.json` |
| `cuda` | 159.5 | 0.038 | 26.28 | 0.0306 | valid (rule C), rule A failed | `results/inference-cuda.json` |
| `cuda-fp32` (TF32 off) | 157.6 | 0.038 | 26.62 | 0.0302 | valid (rule C), rule A failed | `results/inference-cuda-fp32.json` |
| `trt` | not completed | | | | | `results/inference-trt.json` |

- Throughput of `cuda` over `cpu`: 26.28 / 2.65 = 9.9 times; dollars per audio hour 0.3033 / 0.0306 = 9.9 times. The price is the same instance's hourly rate in both rows (SPEC 9), so the cost ratio is the throughput ratio. A CPU-only instance would change the CPU figure.
- Time to first audio: 1408.5 / 159.5 = 8.8 times lower on `cuda`.
- The three texts give the same picture (`short`, `medium`: see the files). The `short` text is the one where fixed costs weigh most: RTF 0.0426 against 0.0381 on `long` for `cuda`.
- Where the nodes ran (`node_placement` in the files, read from ONNX Runtime's verbose log): `cpu` 2060 nodes on the CPU provider; `cuda` 1895 on the CUDA provider and 182 on the CPU provider. Which operators those 182 are was not examined; ONNX Runtime logged 17 inserted memcpy nodes, which are host-device copies inside the timed path.
- Spread: min and max of every metric are in the files. `cpu` `long` has one slow pass (RTF max 0.6753 against a median of 0.3769); the host's 4 vCPUs are shared with whatever else runs on the host, which `flock` does not cover for non-timed work. The median is not affected.
- ONNX Runtime 1.32.0 (`onnxruntime-gpu`, built for CUDA 13.0, run against the CUDA 13.5 libraries on the host). Clocks before and after each run are in `meta`; the SM clock stayed at 2040 MHz.

## Output check: rule A fails, rule C passes

The first part below is the check as run under rule A and is kept as it was written; the rule C section after it supersedes the labels (SPEC 9, amendment of 2026-12-02).

`results/inference-check.json`:

- **Determinism (T8.1):** two `cpu` passes are bitwise identical for all three texts, and the graph has no `Random*` operator. So **rule A** applies: equal sample counts and SNR of at least 30 dB.
- **Sample counts and tokens (T8.2, T8.6):** equal for every provider and text; token hashes match.
- **SNR against `cpu`:** `cuda` 12.26, 12.85 and 10.69 dB (short, medium, long); `cuda-fp32` 22.60, 22.92 and 23.01 dB. Both are below 30 dB, so **both are marked not valid** by the rule written before any run, and their speed numbers stay in the table with that label. The threshold was not changed after seeing this.
- **What the failure means.** ONNX Runtime enables TF32 by default for the CUDA provider; turning it off (`cuda-fp32`, option `use_tf32: 0`) takes the SNR from about 12 dB to about 23 dB and leaves the speed unchanged (26.28 against 26.62 audio s per wall s). The log-mel distance, which compares spectra and ignores phase, is small for both: 0.41 / 0.40 / 0.41 dB for `cuda` and 0.29 / 0.27 / 0.25 dB for `cuda-fp32`. A likely reason (not tested) is that the vocoder builds a sine excitation from a running phase sum (the graph has `Sin` and `CumSum` operators), so tiny rounding differences turn into phase offsets that SNR punishes and a magnitude spectrum does not see.
- **Yardstick (`results/inference-sensitivity.json`).** The same CPU provider, same tokens, a different arithmetic order: with one thread instead of four the SNR against the reference is 36.3, 117.5 and 40.0 dB; with graph optimisation switched off (different operator fusion) it is 25.4, 26.1 and 26.3 dB. So a correct CPU run with a different fusion pattern already lands below 30 dB; the `cuda-fp32` figure of about 23 dB is of the same order. This does not make the GPU audio valid under the rule as written. It says the 30 dB bar is stricter than the model's own sensitivity to operator order, which is a question for the specification (an alternative, a rule C using the log-mel distance with the CPU-versus-CPU-without-fusion spread as its yardstick, would need to be written down and decided before it is applied). It is not applied here.
- Listening: on 2026-12-02 the owner listened to the CPU and CUDA pairs (short, medium, long) and reports they sound the same. That is a note, not part of any rule.

### Rule C (written and its thresholds fixed before any CPU-versus-GPU number under it)

Why: rule A fails a correct CPU run (graph optimisation off, 25.4 to 26.3 dB), so it cannot separate right from wrong for this vocoder. Rule C compares log-mel distance, transcripts (faster-whisper `small.en`, CPU fp32) and duration; the thresholds come only from CPU-versus-CPU runs (one thread, two threads, graph optimisation off, basic graph optimisation) plus a declared margin. Files: `results/inference-check-c-cpu.json` (yardstick), `results/inference-check-c.json` (providers). Commit `f992562` holds the amendment and the CPU file; the GPU file was computed after it.

- **Thresholds:** log-mel distance at most 0.4206 dB (2 times the largest CPU-versus-CPU distance, 0.2103 dB); word error rate at most 0.02 (CPU variants all gave 0, plus 0.02); durations within 1 %.
- **Measured, `cuda`:** log-mel 0.416 / 0.396 / 0.410 dB (short, medium, long); word error rate 0 for all three; durations equal. Passes. The log-mel margin is thin: 0.416 against 0.4206. The distances had been seen under rule A before the factor 2 was chosen, which the amendment says.
- **Measured, `cuda-fp32`:** log-mel 0.289 / 0.266 / 0.253 dB; word error rate 0; durations equal. Passes.
- **What this does not show:** one recogniser on three short texts, a word error rate of 0 on short texts has little resolution, and the check is blind to artefacts that neither the mel envelope nor the recogniser notices. `trt` did not run, so it has no rule C row.
- **Environment note.** `faster-whisper` depends on the CPU package `onnxruntime`, which replaces the files of `onnxruntime-gpu` in the same environment. The `check_c` runs used that environment (CPU variants ran on the CPU build 1.32.0; their numbers equal the earlier sensitivity file). The timing runs below were made after `uv sync --group inference --reinstall-package onnxruntime-gpu`, which restored the CUDA provider. Do not put the `asr` group in the environment used for timing.

## Re-timing of 2026-12-02 (`results/inference-recheck.json`)

Same protocol and commands as the committed runs (`inference.run`, `flock /tmp/gpu-timing.lock`), repository commit `f992562`, written to separate files; the committed results are untouched. `long` text, medians:

| Provider | Time to first audio, recheck / committed (ms) | RTF | Audio s per wall s | $ per audio hour |
|---|---|---|---|---|
| `cpu` | 1406.7 / 1408.5 | 0.3765 / 0.3769 | 2.656 / 2.653 | 0.3030 / 0.3033 |
| `cuda` | 157.5 / 159.5 | 0.0375 / 0.0381 | 26.64 / 26.28 | 0.0302 / 0.0306 |
| `cuda-fp32` | 158.2 / 157.6 | 0.0378 / 0.0376 | 26.49 / 26.62 | 0.0304 / 0.0302 |

The runs repeat within about 1.4 % (throughput) and 1.3 % (time to first audio). Throughput of `cuda` over `cpu` is 26.64 / 2.656 = 10.0 times in the recheck (9.9 committed). The README table still shows the committed run.

## TensorRT: not completed

Box: the SPEC says 60 minutes, the brief for this build said 45; the work took roughly 20 minutes of the 45 and stopped at a clear dead end. `results/inference-trt.json` has `status: "not completed"`, the reason and ONNX Runtime's first error lines.

- TensorRT is not on the host. `onnxruntime-gpu` 1.32.0's TensorRT provider links `libnvinfer.so.10`, so TensorRT 10 for CUDA 13 was installed from PyPI into the project environment (`tensorrt-cu13-libs`; the package fetches the libraries from NVIDIA's package index) and put on `LD_LIBRARY_PATH`.
- Result with 10.16.1.11 and with 10.13.3.9: the session is created, and the first `run` fails while TensorRT builds the engine: "Myelin graph could not be created" and then `buildSingleLayer.cpp: Error Code 2: Internal Error (Assertion rb->initializeTactic(tactic, context) failed)`. The ONNX Runtime message is "TensorRT EP failed to create engine from network".
- Tried without effect: builder optimisation level 0, 1 and the default; both TensorRT versions; a shape-annotated copy of the model (`onnx.shape_inference` with data propagation; `onnxruntime.tools.symbolic_shape_infer` itself crashes on this graph); excluding operator types (`STFT`, `LSTM`, `NonZero`, `ScatterND`, `CumSum`, `Range`) from the TensorRT provider, which splits the graph into pieces that fail to parse ("has no shape specified", and a parse error at a `Gather` node).
- Not tried: rewriting the model graph for TensorRT, TensorRT 11 (the provider links version 10), or another ONNX Runtime build. All three are outside the time box and the SPEC.
- A silent fallback was found and removed on the way: ONNX Runtime's Python `run()` catches a failing provider, switches the session to CUDA and CPU, retries once, and `get_providers()` after that is not what the first call reported. A first TensorRT attempt therefore produced CUDA numbers (identical SNR, 12.26 dB, to the `cuda` run) labelled as TensorRT. `inference/run.py` now calls `session.disable_fallback()` and fails if the provider list changes during the run. The `cuda` and `cuda-fp32` files in `results/` were produced after that change.

## Things to know when reading the setup

- The GPU host had no `uv`; it was installed with `pip install --user uv`. `misaki[en]` installed `en-core-web-sm` (a spaCy model wheel) from the spaCy GitHub release, as its own installer does, plus PyTorch as a dependency; none of that is used by a timed path. `espeakng-loader` 0.2.4 provided the espeak fallback.
- `onnx` was added to the `inference` dependency group for the operator scan of the graph (rule A or B); it is used only by `inference/check.py`.
- Pinned inputs are in [DATA.md](DATA.md): revision `1939ad2a8e416c0acfeecc08a694d14ef25f2231`, file hashes, graph inputs and output.
- The `cpu` file was written by commit `76befe4`, the `cuda`, `cuda-fp32` and `trt` files by `931a1cd`; between them only the failure handling of `inference/run.py` changed (see `LOG.md`).
- Single stream, batch 1, one voice, fp32: this is a latency set-up on one L4, not a throughput study.
