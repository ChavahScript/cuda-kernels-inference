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
| `inference/split.py` | The cut of SPEC 9's amendment of 2026-12-07: the three pieces and their cut tensors, the TensorRT-only session settings and profiles, the sine-argument rewrite, and `SplitSession`, which runs the three sessions as one. |
| `inference/trt_probe.py` | TensorRT called directly on the whole graph, on prefixes of it (two bisections) and on the pieces, with its verbose log; writes `results/locked/trt-kokoro-probe.json`. |
| `inference/split_mix.py` | Diagnosis: each piece on the CPU provider or in TensorRT, each mix's audio against the `cpu` audio. |
| `inference/split_values.py` | Diagnosis: the decoder's stage tensors on the CPU provider and in TensorRT, from the same inputs. |

One sentence is one model call. `inference/run.py` times `session.run` on numpy inputs already prepared, so host-to-device and device-to-host copies are inside the time (SPEC 9). The first call of a text's first sentence is the time to first audio.

## Results

All rows are the `long` text (8 sentences, 34.975 s of audio), medians of 10 timed passes. Source files in the last column. The table in README is generated from the same files.

| Provider | Time to first audio (ms) | RTF | Audio s per wall s | $ per audio hour | Output check | File |
|---|---|---|---|---|---|---|
| `cpu` (4 vCPUs) | 1408.5 | 0.377 | 2.65 | 0.3033 | reference | `results/inference-cpu.json` |
| `cuda` | 159.5 | 0.038 | 26.28 | 0.0306 | valid (rule C), rule A failed | `results/inference-cuda.json` |
| `cuda-fp32` (TF32 off) | 157.6 | 0.038 | 26.62 | 0.0302 | valid (rule C), rule A failed | `results/inference-cuda-fp32.json` |
| `trt` | not completed | | | | | `results/inference-trt.json` |

The `trt` row is the attempt of 2026-12-02/03. The second attempt of 2026-12-07 and a re-timing of `cpu` and `cuda` with the clocks locked are in [TensorRT, second attempt](#tensorrt-second-attempt-2026-12-07-the-whole-graph-in-three-engines-audio-fails-rule-c).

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
- On 2026-12-07 the same TensorRT version ran directly, without ONNX Runtime, on a transformer block (next section), and a second attempt on Kokoro found the failing part and ran the whole graph in TensorRT as three engines; its audio fails rule C (the section after next).

## TensorRT on a transformer block (2026-12-07, SPEC 15)

[SPEC 15](SPEC.md#15-transformer-block-tensorrt-pytorch-and-this-repositorys-kernels) defines the block, the checks and the timing. Results: `results/locked/trt-block-build.json` (the engines) and `results/locked/trt-block.json` (checks, kernels and times), with the clocks locked at 810 MHz and 6251 MHz (trace `results/locked/gpu-trace-trt-block.json`: every sample at those clocks, none throttled).

**What was reused and what changed.**

- The same TensorRT build as the Kokoro attempt: 10.16.1.11 for CUDA 13. The libs wheel that uv had built from PyPI's stub package on 2026-12-02 is the file NVIDIA's index serves (SHA-256 `91142c8a…`, the hash in `uv.lock`), so the `trt` dependency group pins that wheel from NVIDIA's index, and the bindings 10.16.1.11 from PyPI. They install the module as `tensorrt_bindings`; the name `tensorrt` comes from the meta-package `tensorrt-cu13`, an sdist, which is not needed. Also in the group: `onnx` 1.23.2 and `onnxscript` 0.7.2 (versions in `meta` of both files). With torch 2.11.0+cu128 in the same process: `libnvinfer.so.10` links the CUDA runtime statically (it needs no `libcudart`), so TensorRT's CUDA 13 build and PyTorch's CUDA 12.8 runtime share the GPU's buffers and streams.
- TensorRT is called directly (ONNX parser, builder, runtime), not as an ONNX Runtime provider. This path has no fallback: what TensorRT cannot parse or build is an error. Both graphs (`torch.onnx.export`, dynamo exporter, opset 18) parsed with no error and built with no TensorRT warning (`parser_errors`, `log` in the build file): 133 network layers became 9 engine layers in 29.415 s for the block, 2.358 s for the attention.
- Every row lists the CUDA kernels of one of its calls (`kernels`, from the PyTorch profiler), so a TensorRT time cannot come from PyTorch code; a planted bug that does exactly that is caught by this check (TESTING 11, `results/planted.txt`).

**Result: neither of these two engines passes its output check, so neither has a valid number.** The second block engine of 2026-12-13, below, does.

- Block engine, on the benchmark input: largest error against the fp64 key 8.517e-3 and RMS error 1.404e-3; PyTorch's fp16 run, the control, 4.526e-3 and 5.163e-4. The rule fixed before the run allows twice the control: the largest error passes (limit 9.05e-3), the RMS error does not (2.72 times). The control itself is within its bounds. (`accuracy` in `trt-block.json`.)
- A likely cause, from the engine's own kernels, tested only together with the fp32 attention (the second engine below): TensorRT fused the first MLP GEMM with the GELU, and that kernel is `sm80_xmma_gemm_f16f16_f16f16_f16_…_fused`, which accumulates in fp16; its other three GEMMs are `…f16f16_f16f32_f32…` (fp32 accumulation), as are all of PyTorch's. SPEC 15 estimated about 3e-3 of RMS error for fp16 accumulation over K = 8192; this GEMM has K = 1024, which gives less. TensorRT 10.16 has no setting for the accumulation type of an fp16 product, so the strongly typed fp16 graph leaves the choice to TensorRT.
- Attention engine, on the block's q, k, v: largest error 9.396e-3, outside section 5's `3e-3 + 3e-3·|ref|`; PyTorch's FlashAttention and the repository's fused kernel have 9.593e-4 on the same inputs and pass. TensorRT's fused attention kernel (`_gemm_mha_v2`) does not say in its name what it computes in fp16; that was not examined further.
- Speed, for the record and not as a valid comparison: the block engine took 10.930 ms per call against 11.481 ms for PyTorch eager (105.04 % of PyTorch's speed), the attention engine 2.510 ms against 1.871 ms for FlashAttention (74.54 %). In one profiled call TensorRT's block ran 9 kernels: its fused first-MLP-GEMM-and-GELU kernel took 3.455 ms, where PyTorch spends 1.109 ms on the GELU kernel alone besides the GEMM; its attention kernel 2.039 ms against FlashAttention's 1.868 ms; and it spends 0.366 ms rearranging q, k and v into heads, which PyTorch's FlashAttention reads in place. The attention engine adds three layout copies around its attention kernel (0.510 ms in one call).
- What this does not show: a TensorRT engine with fp32 accumulation everywhere. The only way to ask for it in a strongly typed graph is to write the products in fp32 (casts in the graph); SPEC 15 fixed the export before the run, so a second design needed its own specification. It was specified and built on 2026-12-13, after this result: next section.

**The parts on this repository's kernels** (same tensors, `pct_torch` in `trt-block.json`): the fused attention at 3.0567 TFLOP/s, 8.32 % of FlashAttention's speed (CUDA cores only, PLAN); GEMM v4 at 63.52 % (QKV), 61.01 % (output projection), 67.45 % (first MLP GEMM) and 51.38 % (second MLP GEMM, K = 8192) of cuBLAS with the same fp32 output; LayerNorm at 68.2 % of PyTorch's (an L2-resident call, not a bandwidth). cuBLAS with fp16 output, as the block uses it, runs at 95.89 to 102.9 % of cuBLAS with fp32 output on these shapes. These kernels were the `compute_75` build. The same command ran again the same day with the `sm_89` build and the same engines (SPEC 12, amendment of 2026-12-07; `results/locked-sm89/trt-block.json`, which README's table shows): the block check and every part's largest error are the same to the last digit; GEMM v4 at 63.6, 61.0, 67.57 and 51.53 %, the fused attention at 8.32 %, LayerNorm at 68.32 %; the TensorRT and PyTorch times within 0.15 % of the first run.

**Second block engine: every matrix product in fp32 (2026-12-13).** Specified after the result above was seen, on the owner's decision of 2026-12-07, and before this engine was exported, built or timed ([SPEC 15, amendment of 2026-12-13](SPEC.md#amendment-of-2026-12-13-a-second-block-engine-with-every-matrix-product-in-fp32-trt_f32acc)): the same block, export and builder settings, with every matrix product given its fp16 operands cast to fp32 and its result cast back to fp16 (`block_forward(..., product_dtype=torch.float32)`); the attention runs in fp32 as a whole. TF32 stays at TensorRT's default (on): the operands of the linear layers and q, k and v are fp16 values, which TF32 holds exactly; the second attention product takes the fp32 probabilities, which TF32 rounds to 11 significant bits. The same check and limits as the first engine, plus a screen of the kernel names: every matrix-product kernel must state fp32 accumulation. One variant, built once and timed once. Results: `results/locked-sm89/trt-block-f32acc-build.json`, `trt-block-f32acc.json`, trace `gpu-trace-trt-block-f32acc.json`, clocks at 810 and 6251 MHz (`clock-lock-trt-block-f32acc.txt`).

- Build: the exported graph has 16 `Cast` nodes and six MatMul nodes, all with fp32 inputs and outputs (`products` in the build record). It parsed with no error and built with no TensorRT warning: 153 network layers became 14 engine layers in 32.981 s. TensorRT folded the casts around the four linear layers into GEMMs that read fp16 operands and accumulate in fp32 (`sm80_xmma_gemm_f16f16_f16f32_f32_…`, the first MLP product again fused with the GELU, now with an fp32 accumulator); the weights stay fp16 in the engine (42 234 284 bytes, against 42 180 004 for the first engine). For the same fp16 values this is the arithmetic the graph asks for, since the cast up is exact. The attention was not fused: its two products run as separate TF32 GEMMs (`sm86_xmma_gemm_f32f32_tf32f32_f32_…` and `sm80_xmma_gemm_f32f32_tf32f32_f32_…`) with an fp32 softmax kernel between them, on scores of shape 4 x 16 x 2048 x 2048 in fp32 (1 GiB).
- Check 1 passes, on the benchmark input: largest error 4.067e-3 and RMS error 5.471e-4 against the fp64 key, with PyTorch's fp16 run at 4.526e-3 and 5.163e-4 (limits 9.052e-3 and 1.033e-3). That is 0.90 and 1.06 times PyTorch's own error, where the first engine had 1.88 and 2.72 times. The kernel screen passes: six launches of four matrix-product kernels, every name with an fp32 accumulator, none of PyTorch's kernels (`screen` in `trt-block-f32acc.json`).
- Speed: 27.862 ms per call against 11.485 ms for PyTorch eager in the same run, 41.22 % of PyTorch's speed (14.80 against 35.90 TFLOP/s, IQR 0.23 % and 0.04 %). In one profiled call the four linear layers take 8.129 ms, against 8.108 ms in the first engine, three of the four ran the same fp32-accumulating kernel in both engines (4.652 and 4.653 ms), and only the first MLP kernel changed accumulator, from 3.456 to 3.477 ms (+0.6 %), each figure from one profiled call of a different run. The unfused fp32 attention takes 18.389 ms in its two GEMMs and softmax (4.583, 9.110 and 4.696 ms) plus 0.932 ms of layout and cast kernels, where the first engine's fused fp16 attention kernel took 2.041 ms, plus 0.369 ms for its own head-split kernel.
- What this shows and what it does not: with every product given fp32 operands, TensorRT's block passes the check, with a largest error below PyTorch's fp16 block and an RMS error 6 % above it, and on this L4 at 810 MHz it is 2.43 times slower than PyTorch eager, because of how TensorRT ran the attention in fp32. The engine changes two things against the first one, the first MLP product's accumulator and the whole attention (fused fp16 kernel against unfused fp32 with TF32 products), so it does not say which of the two caused the first engine's error. The amendment allows one variant; no engine that changes only one of them was built (PLAN, Not done). The attention engine of SPEC 15 was not built again and still fails its check.

**Reproduce** (GPU host, clocks locked as SPEC 6, `CK_GIT` the Mac commit):

```sh
uv sync --group dev --group gpu --group trt
flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py build --out results/locked/trt-block-build.json
scripts/gpu_trace.sh results/locked/gpu-trace-trt-block.csv flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py run --out results/locked/trt-block.json
python3 scripts/gpu_trace.py summary results/locked/gpu-trace-trt-block.csv --out results/locked/gpu-trace-trt-block.json
uv run --group gpu --group trt pytest -q -rfEx tests/py/test_trt_block.py   # run on 2026-12-14 UTC (results/tests-python.txt): the T13.5 and T13.6 screens pass, their accuracy checks xfail with the recorded figures (the finding above)
# second block engine (SPEC 15, amendment of 2026-12-13), clocks locked, files in results/locked-sm89/
flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py build-f32acc --out results/locked-sm89/trt-block-f32acc-build.json
scripts/gpu_trace.sh results/locked-sm89/gpu-trace-trt-block-f32acc.csv flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py run-f32acc --out results/locked-sm89/trt-block-f32acc.json
python3 scripts/gpu_trace.py summary results/locked-sm89/gpu-trace-trt-block-f32acc.csv --out results/locked-sm89/gpu-trace-trt-block-f32acc.json
```

## TensorRT, second attempt (2026-12-07): the whole graph in three engines, audio fails rule C

[SPEC 9, amendment of 2026-12-07](SPEC.md#amendment-of-2026-12-07-tensorrt-second-attempt-trt-split) fixed the design, the check and the timing before any TensorRT audio existed. Two variants were added afterwards, each written into the SPEC before it ran, and the order is said there. Box: about two hours of work from 05:43 UTC; the last diagnosis wrote its file at 06:42 UTC (`meta.date` of `results/locked/trt-split-decoder-values.json`), and the documents, the test records and the clock reset followed (LOG). Same TensorRT build as before (10.16.1.11 for CUDA 13, the `trt` group's libraries on `LD_LIBRARY_PATH`), ONNX Runtime 1.32.0.

**Where the engine build fails** (`results/locked/trt-kokoro-probe.json`, written by `inference/trt_probe.py`, which calls TensorRT directly and keeps its verbose log):

- TensorRT's ONNX parser takes all 2463 nodes (8530 network layers) with no error. The build of the whole graph fails after 9.6 s with the messages of the first attempt, "Myelin graph could not be created" and the `initializeTactic` assertion. So the failure is TensorRT's own, not ONNX Runtime's.
- Builds of the first n nodes, with every tensor they pass on made an output: every prefix built up to n = 1321 succeeded, and every prefix from n = 1322 on failed (14 of 14 builds in the record). The prefix of 1322 nodes ends at `/encoder/Range`. That node builds the frame index 0 … F − 1 from the sum of the predicted durations, so the number of frames F is known only after the durations are computed (a data-dependent shape). A prefix that ends there fails with "Assertion volume < kSHAPE_TENSOR_MAX_VOLUME failed". The first prefix that shows the whole graph's Myelin warning ends at `/decoder/decoder/generator/Pad` (n = 1560), with "Could not find any implementation for node {ForeignNode[…]}".
- The three parts that the alignment separates build on their own (`pieces` in the same file): `encoder` (964 nodes, up to the durations) in 10.2 s; `align` (17 nodes, F data-dependent at its output) in 3.4 s; and `decoder` (1483 nodes: the F0 and energy predictors with their LSTM, the decoder, the generator, the STFT and the inverse STFT) in 84.4 s, once F is an input dimension with a profile of 1 to 2048 frames.

**What ran** (`trt-split`, `inference/split.py`). The graph cut at the alignment into three ONNX files, each in an ONNX Runtime session whose only provider is TensorRT, with the CPU fallback switched off: every node runs in TensorRT, or the session is not created. The three sessions were created in 94.38 s (three engine builds), and ONNX Runtime placed the three graphs as three TensorRT nodes, none on the CPU (`node_placement`, `cold_start` in `results/locked/inference-trt-split.json`). The cut changes no arithmetic: on the CPU provider with graph optimisation off, the three pieces in sequence give the waveform of the whole graph bit for bit (TESTING T8.8, passed on the host). No node needed ONNX Runtime's CUDA provider.

**Output check: fails** (`results/locked/inference-check-c.json`, rule C with its thresholds of 2026-12-02: log-mel distance at most 0.4206 dB, word error rate at most 0.02, durations within 1 %):

| Provider | Log-mel distance, short / medium / long (dB) | Word error rate | Durations | Rule C |
|---|---|---|---|---|
| `cuda` (re-run with the clocks locked) | 0.416 / 0.396 / 0.410 | 0 | equal | passes |
| `trt-split` | 2.826 / 2.818 / 2.832 | 0 | equal | fails |
| `trt-split-fp32` (TF32 off) | 2.833 / 2.807 / 2.820 | 0 | equal | fails |
| `trt-split-sin` (sine argument reduced) | 2.833 / 2.811 / 2.825 | 0 | equal | fails |

TensorRT's audio has the CPU's words and timing (equal sample counts, so equal predicted durations), but its log-mel spectrogram is about 2.8 dB away from the CPU's on average, 6.7 times the limit. So no TensorRT row has a valid number. The variants:

- `trt-split-fp32` builds the engines with `NVIDIA_TF32_OVERRIDE=0`, added to see whether TF32 explains the failure, as `cuda-fp32` was for `cuda`. It does not: its distances are within 0.012 dB of those of `trt-split`. The kernels show that TF32 was off: in three profiled calls, 13 of the 125 kernel names of `trt-split` contain `tf32` and none of the 119 of `trt-split-fp32` do (Nsight Systems, `results/locked/nsys-trt-split-kernels.csv` and `nsys-trt-split-fp32-kernels.csv`).
- `trt-split-sin` reduces the argument of the harmonic source's sine to [-π, π] before the sine (exact in real arithmetic; within 1e-5 in fp32, TESTING T8.10). It was added because a fast sine loses accuracy on large arguments. Its distances are within 0.007 dB of those of `trt-split`.

**Where the audio changes** (diagnosis, not checks):

- Piece by piece (`results/locked/trt-split-mix.json`, `inference/split_mix.py`; each piece on the CPU provider or in its TensorRT session): with the three pieces on the CPU provider, the audio equals the reference (log-mel distance 0). With TensorRT for `encoder` and `align` and the CPU for `decoder`, the distance is 0.318 / 0.402 / 0.400 dB, inside the limit. With TensorRT for `decoder` alone, it is 2.826 / 2.806 / 2.820 dB. The change comes from the decoder engine.
- Inside the decoder (`results/locked/trt-split-decoder-values.json`, `inference/split_values.py`). The decoder piece gets 14 stage tensors as extra outputs, and the CPU provider and a TensorRT engine of that graph get the same inputs (first sentence of each text). Relative RMS differences: 2.0e-7 to 2.1e-7 at the prosody LSTM, about 1.0e-6 in the F0 branch, 5.9e-6 to 6.1e-6 for F0 at the sample rate. Then 2.1 to 2.5 % for the harmonic source's sines, 1.1 to 2.8 % after its linear layer and tanh, and 1.0 to 2.6 % for its STFT. The decoder's own path stays at 1.9e-4 to 2.3e-4 (the last decoder block and the first up-sampling). After the harmonic branch joins (the second up-sampling) the difference is 7.3 to 7.5 %, then 6.0 to 6.2 % at `conv_post`, 36 to 38 % for the magnitude after `Exp`, and 34.6 to 35.4 % for the waveform.
- So the first clear divergence is the harmonic source: its sines differ by about 2 % while the F0 they are made from agrees to about 6e-6. Since reducing the sine's argument did not change the result, the likely place is the argument itself: a running sum (`CumSum`) of the F0, scaled by 2π and by the up-sampling factor. It grows to large values, where a different order of additions changes it. That is not tested: the `CumSum` output and the sine's input were not among the compared tensors, and it was not checked whether TensorRT kept the rewrite as written.
- The raw arctangent of the source's STFT differs much more (relative RMS 0.97 to 1.00). No bin of that STFT is exactly zero, and the difference is larger in weak bins. But the raw arctangent jumps by π where the real part changes sign, and the graph corrects that afterwards, so this figure overstates the difference in the phase the generator receives. That corrected phase was not compared.
- Why ONNX Runtime's CUDA provider does not show the same change was not examined (its 182 CPU nodes are counted but not named).

**Times, for the record and not a comparison** (the clocks locked at 810 MHz and 6251 MHz; in the three traces `results/locked/gpu-trace-inference.json`, `-2.json` and `-3.json`, every sample is at those clocks and none is throttled; `long` text, medians of 10 passes):

| Provider | Time to first audio (ms) | RTF | Audio s per wall s | $ per audio hour | Rule C | File |
|---|---|---|---|---|---|---|
| `cpu` | 1420.1 | 0.3799 | 2.63 | 0.3058 | reference | `results/locked/inference-cpu.json` |
| `cuda` | 160.5 | 0.0384 | 26.06 | 0.0309 | passes | `results/locked/inference-cuda.json` |
| `trt-split` | 53.9 | 0.0147 | 67.91 | 0.0119 | fails | `results/locked/inference-trt-split.json` |
| `trt-split-fp32` | 74.1 | 0.0193 | 51.72 | 0.0156 | fails | `results/locked/inference-trt-split-fp32.json` |
| `trt-split-sin` | 53.8 | 0.0147 | 68.15 | 0.0118 | fails | `results/locked/inference-trt-split-sin.json` |

- The TensorRT rows are the speed of audio that fails the check. The README's locked table shows them as `[X]`.
- `cuda` with the clocks locked is within 1 % of its unlocked run of 2026-12-02/03 (160.5 against 159.5 ms, 26.06 against 26.28 audio s per wall s, `results/inference-cuda.json`): its time is not set by the GPU's clock.
- Cold start: 94.38 s for `trt-split`, which builds three engines, and 1.10 s for the `cuda` session.

**Not done in the box:** comparing the sine's argument and the corrected phase between the CPU and TensorRT; a fix for the harmonic source, for example the source on the CPU provider with the rest of the decoder in TensorRT, which would need its own amendment; TensorRT called directly for the pieces; TensorRT 11; fp16.

**Reproduce** (GPU host, clocks locked as SPEC 6, `CK_GIT` the Mac commit, the TensorRT libraries on the library path):

```sh
uv sync --group dev --group gpu --group trt --group inference
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/tensorrt_libs:$LD_LIBRARY_PATH
flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.trt_probe all --out results/locked/trt-kokoro-probe.json
scripts/gpu_trace.sh results/locked/gpu-trace-inference.csv bash -c "flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider cpu --out results/locked/inference-cpu.json && flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider cuda --out results/locked/inference-cuda.json && flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider trt-split --out results/locked/inference-trt-split.json"
scripts/gpu_trace.sh results/locked/gpu-trace-inference-2.csv flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider trt-split-fp32 --out results/locked/inference-trt-split-fp32.json
scripts/gpu_trace.sh results/locked/gpu-trace-inference-3.csv flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider trt-split-sin --out results/locked/inference-trt-split-sin.json
# rule C in its own environment: faster-whisper's CPU onnxruntime would replace onnxruntime-gpu
UV_PROJECT_ENVIRONMENT=.venv-asr uv run --group inference --group asr python -m inference.check_c gpu --runs results/locked --out results/locked/inference-check-c.json
flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.split_mix --out results/locked/trt-split-mix.json
flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.split_values --out results/locked/trt-split-decoder-values.json
```

The kernel lists come from `nsys profile --trace=cuda` around three calls of the first sentence of `short` on each variant's cached engines (the script is in LOG), then `nsys stats --report cuda_gpu_kern_sum --format csv`.

## Things to know when reading the setup

- The GPU host had no `uv`; it was installed with `pip install --user uv`. `misaki[en]` installed `en-core-web-sm` (a spaCy model wheel) from the spaCy GitHub release, as its own installer does, plus PyTorch as a dependency; none of that is used by a timed path. `espeakng-loader` 0.2.4 provided the espeak fallback.
- `onnx` was added to the `inference` dependency group for the operator scan of the graph (rule A or B); it is used only by `inference/check.py`.
- Pinned inputs are in [DATA.md](DATA.md): revision `1939ad2a8e416c0acfeecc08a694d14ef25f2231`, file hashes, graph inputs and output.
- The `cpu` file was written by commit `76befe4`, the `cuda`, `cuda-fp32` and `trt` files by `931a1cd`; between them only the failure handling of `inference/run.py` changed (see `LOG.md`).
- Single stream, batch 1, one voice, fp32: this is a latency set-up on one L4, not a throughput study.
