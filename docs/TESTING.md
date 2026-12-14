# Tests

Every test has a number, cites the [SPEC](SPEC.md) section it checks, and gets its expected values from SPEC, never from a run of the code. Changing an expected value or a tolerance needs a derivation from SPEC, in its own commit, with the reason. Seeds are fixed below and never re-rolled after a failure.

Two harnesses run the same checks from two sides:

- **CUDA tests** (`tests/cuda/test_<family>.cu`, a small assert framework in `tests/cuda/check.h`, registered with CTest): fp64 host keys, cuBLAS for GEMM. Run: `ctest --test-dir build --output-on-failure`.
- **Python tests** (`tests/py/`, pytest, marker `gpu` for anything that needs CUDA): PyTorch keys through the `ctypes` binding `py/ckernels.py`. Run: `uv run pytest -q` on the GPU host, `uv run pytest -q -m "not gpu"` anywhere.

A test that needs a GPU and finds none is **skipped** (CTest exit code 77, pytest `skip`), never passed.

Seeds: inputs for test `Tn.m` use seed `1000·n + m` (CUDA: `std::mt19937_64`, Python: `torch.Generator().manual_seed`). The two harnesses therefore draw different numbers from the same distributions; that is intended.

## 1. Reduction (SPEC 1)

| # | Check | Shapes | Pass |
|---|---|---|---|
| T1.1 | `ones` | all SPEC 1 test sizes | `out == n` for `n ≤ 2^24`; `|out − n| ≤ 4` for `2^24 + 3` |
| T1.2 | `ints` (`i mod 7`) | sizes ≤ 2^22 | exact |
| T1.3 | `uniform` | all sizes | `|out − ref| ≤ 1e-5·Σ|x| + 1e-30` |
| T1.4 | `n = 0` | — | `out == 0.0f` |
| T1.5 | determinism | `n = 1 000 003`, `uniform` | 5 calls give the same bits |
| T1.6 | bad arguments | null pointer, `n < 0` | returns `CK_ERR_INVALID`, writes nothing |
| T1.7 (py) | `uniform` against `torch.sum(x.double())` | `n ∈ {1, 1025, 1 000 003}` | as T1.3 |

## 2. Row softmax (SPEC 2)

| # | Check | Shapes | Pass |
|---|---|---|---|
| T2.1 | fp32 `normal` | all SPEC 2 shapes | `atol 1e-6, rtol 1e-5`; each row sums to 1 within `1e-5` |
| T2.2 | fp32 `large` | all shapes | as T2.1; no `inf`/NaN in output |
| T2.3 | fp32 `masked` | all shapes with `cols ≥ 2` | as T2.1; masked entries exactly `0` |
| T2.4 | fp16 `normal`, `large`, `masked` | all shapes | `atol 1e-4, rtol 2e-3`; row sum within `cols·2^-11 + 1e-3` |
| T2.5 (py) | fp32 and fp16 against `torch.softmax(x.double(), -1)` | `3×1000, 64×4097, 2×65536` | as T2.1 / T2.4 |
| T2.6 | bad arguments | `rows = 0`, `cols = 65537` | `CK_ERR_INVALID` |

## 3. LayerNorm (SPEC 3)

| # | Check | Shapes | Pass |
|---|---|---|---|
| T3.1 | fp32 `normal` | all SPEC 3 shapes | `atol 1e-4, rtol 1e-4` |
| T3.2 | fp32 `offset` (1000 + N(0,1)) | all shapes with `cols ≥ 2` | `atol 5e-3, rtol 1e-3` (fails the one-pass variance) |
| T3.3 | `constant` rows (0.5) | `1×7, 64×4097` | `y == β` exactly |
| T3.4 | fp16 `normal` and `offset` (100 + N(0,1)) | all shapes | `atol 2e-3, rtol 2e-3` |
| T3.5 (py) | fp32 and fp16 against `F.layer_norm` in fp64 | `128×768, 64×4097` | as T3.1 / T3.4 |
| T3.6 | bad arguments | `eps ≤ 0`, `cols = 0` | `CK_ERR_INVALID` |

## 4. GEMM ladder (SPEC 4)

Each row runs for **every version 1–4**.

| # | Check | Shapes | Pass |
|---|---|---|---|
| T4.0 | the cuBLAS key itself | `17×33×65, 127×129×255, 256³` `uniform` | cuBLAS within the SPEC 4 bound of the fp64 key (so a wrong `cublasGemmEx` call cannot become the answer key) |
| T4.1 | `small_int` | all SPEC 4 shapes with `K ≤ 1024` | exact equality with fp64 key |
| T4.2 | `uniform` against fp64 key | shapes up to `1000³` | `|C − ref| ≤ 2·K·2^-22·Σ_k|a||b|` per element |
| T4.3 | `uniform` against cuBLAS | `2048³, 1×4096×4096, 4096×1×64` | same bound, with `Σ|a||b|` computed as `cublasGemmEx` on `|A|` and `|B|` (an fp64 host loop is too slow at these sizes; fp32 rounding of a bound is negligible); `max|C − C_cublas|/max|C_cublas|` printed |
| T4.4 | no out-of-bounds writes | `17×33×65` | C allocated with 4 KiB guard bands filled with NaN; guards unchanged |
| T4.5 | version 4 uses tensor cores | `4096³` | ncu tensor-pipe metric of SPEC 8 `> 0` (run by `scripts/profile.sh`, recorded in `results/ncu/summary.json`; this is a profiling check, not a CTest) |
| T4.6 (py) | every version against `(A.double() @ B.double())` | `127×129×255, 513×257×1023` | as T4.2 |
| T4.7 | bad arguments | version 0 and 5, `M = 0` | `CK_ERR_INVALID` |

## 5. Attention (SPEC 5)

Each row runs for **naive and fused**, `causal ∈ {0, 1}`.

| # | Check | Shapes | Pass |
|---|---|---|---|
| T5.1 | `normal` against fp64 host key | SPEC 5 shapes with `B·H·S² ≤ 2^22` | `atol 3e-3, rtol 3e-3` |
| T5.2 | `peaked` | same | same; no `inf`/NaN |
| T5.3 | causal row 0 equals V row 0 | all SPEC 5 shapes, `causal = 1` | exact (bitwise fp16) |
| T5.4 | naive and fused agree | `(2,8,1000), (1,2,2048)` | `|O_fused − O_naive| ≤ 3e-3 + 3e-3·|O_naive|` |
| T5.5 (py) | against `F.scaled_dot_product_attention` on `.double()` inputs | `(2,4,128), (1,3,200), (2,8,1000)` | `atol 3e-3, rtol 3e-3`; PyTorch's fp16 result's error printed for comparison |
| T5.6 | `S = 0`, `B = 0`, `H = 0`, `B·H = 1025`, `S = 8193`, `causal = 2`, null pointers, naive without workspace | — | `CK_ERR_INVALID` (a `D ≠ 64` cannot be passed: the API has no `D` argument) |
| T5.7 | causal skips whole tiles | `(4,16,2048)` | fused causal time `< 0.75 ×` fused non-causal time (a profile-free check that the upper tiles are skipped, not just masked; run in the benchmark, recorded in `results/attention.json` `meta`, not a CTest). The single head `(1,1,2048)` launches 32 blocks, fewer than the SMs, so the longest block (the last query tile) does the same work with and without the mask and the wall time cannot drop; it is recorded beside it for that reason |

## 6. Memory and race checks (SPEC 1–5)

`scripts/sanitize.sh` runs the CUDA test executables in a small-shape mode (`CK_TEST_SMALL=1`: shapes with every dimension ≤ 257, which still include sizes that are not multiples of any tile) under:

| # | Tool | On | Pass |
|---|---|---|---|
| T6.1 | `compute-sanitizer --tool memcheck --leak-check full` | every `test_<family>` | `ERROR SUMMARY: 0 errors` |
| T6.2 | `compute-sanitizer --tool racecheck` | every `test_<family>` | `0 hazards` |
| T6.3 | `compute-sanitizer --tool initcheck` | `test_gemm`, `test_attention`, `test_softmax_long` (pass 2 reads the workspace that pass 1 writes) | `0 errors` |
| T6.4 | `compute-sanitizer --tool synccheck` | every `test_<family>` | `0 errors` |

In small mode `test_softmax_long` (SPEC 14) keeps the shapes `1×1, 1×7, 3×1000, 2×4097, 3×12289, 7×1048577` and the `constant` shape `2×4096`: a row must span several blocks, and `7×1048577` several row groups, for the sanitizers to see the split.

The summary lines go to `results/sanitizer.txt`.

## 7. Benchmark sanity (SPEC 6–7)

| # | Check | Pass |
|---|---|---|
| T7.1 | copy-kernel bandwidth at 1 GiB is within 20 % of `cudaMemcpy` D2D at 1 GiB | both recorded in `results/bandwidth.json`; a larger gap means the copy kernel is the wrong denominator and is investigated before any % of copy is reported |
| T7.2 | no memory-bound kernel exceeds 105 % of the bandwidth of its own kind of traffic: softmax and LayerNorm (read + write) of the copy kernel, the reduction (read only) of the read kernel of SPEC 7 (c) | if one does, the byte count or the cache flush is wrong; investigate, do not publish. (The reduction is also reported as % of copy; that figure can exceed 100 %, see SPEC 7.) Exception for softmax and LayerNorm rows whose output is smaller than the L2 cache (48 MB on the L4): their writes can stay in L2 as dirty lines and DRAM sees fewer bytes than counted (Nsight Compute: `dram__bytes_write.sum`, `results/ncu/dram-*.csv`). Such rows are marked `"output_fits_l2": true`, may exceed 105 %, and README does not use them. `scripts/results.py` shows any other row above 105 % as `[X]` (T9.2; added on 2026-12-07, after the first unlocked run of the long-row softmax went above it) |
| T7.3 | every benchmark row's kernel output was checked once in the same process against the key of its test (cheap check at the benchmark shape, cuBLAS for GEMM) | the result file has `"checked": true` per row; a row with `false` is not shown in README |
| T7.4 | clocks before and after are recorded | present in every `meta`; in the runs of 2026-12-06 (`results/unlocked/`, `results/locked/`) and in `results/locked/softmax-long.json` and `softmax-long-torch.json` (SPEC 14) also the clock-event counters of SPEC 6, checked by `tests/py/test_results_files.py` |
| T7.5 | the timer's order statistics (SPEC 6): `stats_of` in `bench/bench_util.h` (CTest `test_bench_util`, host code only, runs without a GPU) `percentile` / `timing_fields` in `bench/attention_torch.py` and `timing_fields` in `bench/softmax_long_torch.py` and `bench/trt_block.py` (`tests/py/test_bench_stats.py`), on the times 1 to N ms in shuffled order for N = 50, 10 and 1 (`scripts/sanitize.sh` skips `test_bench_util`: it makes no CUDA call for compute-sanitizer to attach to) | percentile `q` (0.1, 0.25, 0.5, 0.75, 0.9) is the element at index `⌊q·(N − 1) + 0.5⌋` of the sorted times; the median of `bench/attention_torch.py` is the mean of the two middle times, those of `bench/softmax_long_torch.py` and `bench/trt_block.py` follow the index rule |
| T7.6 | trace summary and clock choice (SPEC 6, amendment of 2026-12-06): `scripts/gpu_trace.py` on a hand-made trace and supported-clocks list (`tests/py/test_gpu_trace.py`) | the values worked out in the test |
| T7.7 | the runs of 2026-12-06 as committed (`tests/py/test_results_files.py`) | every row has `p10 ≤ p25 ≤ median ≤ p75 ≤ p90`; in `results/locked/` the trace of the whole run has no sample with a throttle reason and one SM clock in every sample with utilisation of at least 90 %, and every benchmark's `clocks_before` and `clocks_after` read that clock and memory at 6251 MHz (the clock-event counters are not used here: SPEC 6, correction to steps 3 and 4). The same holds for the SPEC 14 run: `results/locked/softmax-long.json`, `softmax-long-torch.json` and their trace `gpu-trace-softmax-long.json` |
| T7.8 | the runs of the `sm_89` build as committed (SPEC 12, amendment of 2026-12-07; `tests/py/test_results_files.py`): `results/unlocked-sm89/` and `results/locked-sm89/` | every file that `scripts/bench_all.sh` writes (SPEC 1–5, 7 and 14), in both directories, and `results/locked-sm89/trt-block.json` record the clocks and the clock-event counters before and after, and every row has `p10 ≤ p25 ≤ median ≤ p75 ≤ p90`. In `locked-sm89/` the traces of the run and of the block (`gpu-trace.json`, `gpu-trace-trt-block.json`) have no throttled sample and every busy sample at the SM clock of the locked run of 2026-12-06 (`results/locked/gpu-trace.json`) and at memory 6251 MHz, and every file's `clocks_before` and `clocks_after` read that clock and 6251 MHz. Idle samples are not held to the lock, as SPEC 12 (amendment, step 4) states the condition; the test first checked the memory clock of every sample and was changed after the run (LOG). In `unlocked-sm89/` the trace has busy samples above that clock (the lock was off) |

## 8. Inference (SPEC 9)

| # | Check | Pass |
|---|---|---|
| T8.1 | determinism of `cpu` (two runs, same tokens) | recorded as rule A or rule B in `results/inference-check.json` |
| T8.2 | `cuda` against `cpu`, each text | rule A: equal sample counts and SNR ≥ 30 dB; rule B: equal sample counts and log-mel distance ≤ 1.5 × cpu-vs-cpu + 0.1 dB |
| T8.3 | `trt` against `cpu`, if `trt` ran | as T8.2 |
| T8.4 | providers really used | `session.get_providers()` of the `cuda` run lists `CUDAExecutionProvider` first; recorded |
| T8.5 (py, CPU) | metric formulas | `inference/metrics.py`: RTF, audio s per wall s, $/audio hour (`0.8048 / x`), sentence split, tokenisation padding, on hand-made inputs with values worked out in the test |
| T8.6 | tokens identical across providers | the run files store a SHA-256 of each text's token ids; `check.py` compares them |
| T8.7 (py, CPU, CI) | pure parts of `inference/split.py` and `inference/trt_probe.py` (SPEC 9, amendment of 2026-12-07): the frontier of a node prefix and the bisection on hand-made inputs; the three pieces chain (each input is a graph input or an earlier piece's output, the last output is `waveform`); the `trt-split` session settings (TensorRT only, CPU fallback off, `trt_op_types_to_exclude` empty, the profiles of SPEC 9) and those of `trt-split-fp32` (`NVIDIA_TF32_OVERRIDE=0`, its own engine cache); the node, folders and cache of `trt-split-sin` | values worked out in the test |
| T8.8 (py, GPU host: model, `onnx`, `onnxruntime`) | the three pieces written by `inference/split.py`, run in sequence on the CPU provider with graph optimisation off, against the whole graph with graph optimisation off, on the first sentence of each text | bitwise equal waveforms |
| T8.9 (py, CPU, CI) | the piece-by-piece diagnosis of `trt-split` (`inference/split_mix.py`): one provider (`cpu` or `trt`) per piece, the all-CPU control first, `trt-split` itself last | values worked out in the test |
| T8.10 (py, GPU host: `onnx`, `onnxruntime`) | the rewrite of `trt-split-sin` (`split.reduce_sine_argument`) on a one-node graph `Sin(x)`, CPU provider, 100 000 fp32 x of seed 13010 with |x| < 2^17 | within 1e-5 of sin in fp64 of the same x (bound derived in the test) |
| T8.11 (py, CPU) | the decoder value comparison of `inference/split_values.py`: its relative RMS difference on hand-made arrays (0 for equal, 0.2 for an offset of a fifth of the RMS, infinite for a non-zero difference from zeros) and its tensor list (no repeats, the waveform last); the phase difference split between STFT bins that are exactly 0 + 0i on the CPU and the others, on a hand-made 2 x 2 spectrum | values worked out in the test |
| T8.12 (py, CPU, CI) | `inference/run.py` with a fake `onnxruntime` module, no model files (`tests/py/test_inference_run.py`, 2026-12-13): `create_split_session` for `trt-split`, `trt-split-fp32` and `trt-split-sin` makes one session per piece with `TensorrtExecutionProvider` as its only provider, the options and profiles of SPEC 9's amendment of 2026-12-07 and no other option, the session entry `session.disable_cpu_ep_fallback` = `1`, each variant's engine cache, the pieces of `trt-split` for `trt-split-fp32` and those in `models/kokoro-split-sin/` for `trt-split-sin`; `main` sets `NVIDIA_TF32_OVERRIDE=0` before the `trt-split-fp32` sessions and not for the other two, and calls `disable_fallback()` on every piece session before its first call; the provider check on every session: for `trt-split`, any one piece whose first provider is not TensorRT, or whose provider list changes after its first call, or whose session cannot be created, and for `trt`, CUDA first or a change after the first call, give the record `{"status": "not completed", "reason": …}`; for `cuda`, either case is an error and writes no `ok` record | values worked out in the test |
| T8.13 | rule C (SPEC 9, amendment of 2026-12-02) for each GPU provider against `cpu`, each text: `inference.check_c gpu`, with the thresholds fixed from the CPU variants in `results/inference-check-c-cpu.json`; for the providers of the amendment of 2026-12-07, against the `cpu` audio of 2026-12-03 (`results/locked/inference-check-c.json`) | all three hold for every text: log-mel distance at most 0.4206 dB, word error rate at most 0.02, durations within 1 % of the `cpu` duration |
| T8.14 (py, CPU, CI) | pure parts of `inference/check_c.py` (`tests/py/test_inference_check_c.py`): transcripts lower-cased and split into words on every run of characters other than letters, digits and apostrophes; word error rate on hand-made word lists (0 for equal lists and for two empty ones, 1/6 for one substitution in six words, 3/6 for three deletions, 1 against an empty transcript); the duration difference relative to the `cpu` duration; thresholds from CPU rows only (2 × the largest log-mel distance, the largest word error rate + 0.02, durations 1 %) | values worked out in the test |

Which check decides README's label (SPEC 9, amendment of 2026-12-02): rule C, T8.13. A GPU provider is labelled **VALID (rule C)** or **NOT VALID (rule C)**, with ", rule A failed" added when it failed T8.2 or T8.3 under rule A; rule A's results are not deleted or re-scored and stay in `results/inference-check.json`. A provider that fails rule C keeps its numbers in its results file; README's locked Kokoro table shows a GPU row's numbers only if rule C passes (SPEC 11), and a provider recorded as not completed is labelled so.

## 9. Documents and numbers

| # | Check | Pass |
|---|---|---|
| T9.1 (py, CPU, CI) | README results table equals what `scripts/results.py` produces from `results/` | `scripts/results.py --check README.md` exits 0; `tests/py/test_results_table.py` |
| T9.2 (py, CPU, CI) | `scripts/results.py` writes `[X]` for missing files and rows and for rows that fail T7.2 or T7.3, and formats numbers as SPEC 11 says, the transformer-block table of SPEC 15 and the locked Kokoro table of SPEC 9 (amendment of 2026-12-07) included | `tests/py/test_results_table.py` on a temporary results directory |
| T9.3 (review) | every number in README or `docs/` outside the generated table cites a results file that holds it | reviewer, by search; listed in LOG |
| T9.4 (review) | no wording of SPEC/CONTRACT rule 2 appears ("built with agents" and similar) outside `docs/AGENT-WORKFLOW.md` | `grep` in the review |

## 10. Build

| # | Check | Pass |
|---|---|---|
| T10.1 | every target compiles with warnings as errors, CUDA 13.x, `sm_89` (the architecture is checked by T10.4) | CI `cuda-build` job and the GPU host |
| T10.2 | Python lint and format | `ruff check`, `ruff format --check` |
| T10.3 | fresh clone on the GPU host: README commands build and pass | reviewer, recorded in LOG with the commit |
| T10.4 | every CUDA target (`libck.a`, `libck.so`, the benchmarks, `profile_kernel`, the CUDA tests) holds machine code for `sm_89` and for no other architecture (SPEC 12, amendment of 2026-12-07). CTest `test_build_arch` runs `tests/arch/check_arch.sh`, which lists each file's cubins and PTX with `cuobjdump --list-elf` and `--list-ptx`. cuobjdump comes from `$CUOBJDUMP`, the CUDA toolkit or `PATH`, else from PyTorch's Triton package in `.venv` (the GPU host's toolkit has none); without one the test is skipped (exit 77). Host code only: no GPU needed | at least one cubin in every file, and every cubin and every PTX named `sm_89`; the `compute_75` build fails (its cubins and PTX are named `sm_75`) |

## 11. Planted bugs (mutation check)

A check that has never failed counts for nothing. After the code passes, the reviewer applies each patch below on a scratch copy, runs the named test and records that it fails (patches live in `tests/planted/`, applied with `git apply`, never committed to the code):

| Bug | Must be caught by |
|---|---|
| reduction: grid-stride loop starts at `i = 1` | T1.1, T1.2 |
| softmax: no max subtraction | T2.2 |
| softmax: forgets to divide by the sum | T2.1 (row sum) |
| LayerNorm: one-pass `E[x²] − E[x]²` | T3.2 |
| GEMM v2: `__syncthreads()` after the inner loop removed | T6.2 racecheck, likely T4.1 |
| GEMM v3/v4: edge tile not zero-filled | T4.1 on `17×33×65` |
| GEMM v4: one fragment loaded with the wrong leading dimension | T4.1 |
| attention fused: running output not rescaled when the max grows | T5.2 |
| attention fused: causal mask `j ≥ i` instead of `j > i` | T5.3 |
| attention: scale `1/D` instead of `1/sqrt(D)` | T5.1 |
| long-row softmax: chunk sums merged without the factor `exp(m_k − M)` | T12.1, T12.2 |
| long-row softmax: row offset computed as if each row were padded to whole chunks | T12.1 on sizes that are not multiples of 4096 |
| long-row softmax: a chunk of only `-inf` not given the sum 0 (its `exp(-inf - -inf)` is NaN) | T12.3 |
| transformer block: the QKV output split as `[B, S, H, 3, D]` instead of `[B, S, 3, H, D]` | T13.4 |
| transformer block: GELU with the tanh approximation | T13.4 |
| transformer block: the TensorRT runner returns `block_forward`'s output instead of running the engine (a silent fallback) | T13.5's kernel screen (`test_block_engine_kernels`, which must pass on the real engine; before 2026-12-13 the screen was the second half of `test_block_engine`) |
| transformer block, products in fp32 (2026-12-13): the first MLP product left in fp16 | T13.9 |
| transformer block, products in fp32: the screen takes every xmma GEMM as fp32-accumulating, whatever its accumulator | T13.8 |

## 12. Long-row softmax (SPEC 14)

Every row runs the shapes of SPEC 14 unless it names others. The output buffer is filled with NaN bytes (`0xFF`) before each call, so an element the kernel does not write fails the check.

| # | Check | Shapes | Pass |
|---|---|---|---|
| T12.1 | fp32 `normal` | all SPEC 14 shapes | `atol 1e-30, rtol 1e-5`; each row sums to 1 within `1e-5` |
| T12.2 | fp32 `large` and `offset` | all shapes | as T12.1; no `inf`/NaN in the output |
| T12.3 | fp32 `masked` (whole chunks of `-inf` in rows of three or more chunks) | all shapes with `cols ≥ 2` | as T12.1; masked entries exactly `0` |
| T12.4 | fp16 `normal`, `large`, `offset`, `masked` | as T12.1–T12.3 | `atol 2^-24, rtol 2e-3`; row sums within `2^-11 + cols·2^-25 + 1e-5`; masked entries exactly `0` |
| T12.5 | `constant` (0.5), fp32 and fp16 | `2×4096`, `1×16777216` | every output exactly `2^-12` and `2^-24` |
| T12.6 | determinism | `7×1048577`, fp32 `normal` | three calls give the same bits |
| T12.7 | no writes outside `y` | `2×4097`, `3×12289`, fp32 and fp16 `normal` | 4 KiB guard bands before and after `y`, filled with `0xFF` bytes, unchanged |
| T12.8 (py) | fp32 and fp16, `normal` and `offset`, against `torch.softmax(x.double(), -1)`; `masked` entries exactly `0` | `3×32769, 2×1048577` | as T12.1 / T12.4; the error of PyTorch's own fp32 or fp16 result is printed beside ours, not checked |
| T12.9 | bad arguments | `rows = 0`, `cols = 0`, `rows = 2^20 + 1`, `cols = 2^24 + 1`, null `x`, `y` or workspace, `x == y`, `workspace_bytes` one byte short | `CK_ERR_INVALID` |

## 13. Transformer block (SPEC 15)

`tests/py/test_trt_block.py`. T13.1 to T13.3 and T13.7 run anywhere, CI included. T13.4 needs torch (a CPU is enough). T13.5 and T13.6 need the GPU host with the `trt` group: they skip only when `tensorrt_bindings` cannot be imported, and with TensorRT installed a missing engine fails. They use the benchmark's weights (seed 1700, held by the engine) and inputs of their own seeds. Since 2026-12-13 each of them is two tests, so that the kernel screen runs although the accuracy check fails: the screen (`test_block_engine_kernels`, `test_attention_engine_kernels`) must pass; the accuracy check (`test_block_engine`, `test_attention_engine`) fails on the first engines, as recorded in `results/locked/trt-block.json`, and is marked `xfail(strict=True)`. It counts as an expected failure only when the engine fails as recorded, and the test then declares it with `pytest.xfail()` and its measured figures, which the test record's `-rfEx` prints (SPEC 10). T13.5: the control valid and the verdict's only reason the RMS error above twice the control's, as recorded on the benchmark input; the verdict on this test's input (seed 13005) was in no results file, so the first host run of the split tests was to confirm it, and a different verdict would have been a finding to record; that run (2026-12-14 UTC, `results/tests-python.txt`) gave exactly that verdict, RMS 2.717 and largest 1.615 times the control's. T13.6: finite outputs outside SPEC 5's tolerance with the largest error between 1.015e-2 and 1.241e-2, 0.9 and 1.1 times the 1.128e-2 printed for this test's inputs (in `results/tests-python.txt` as written at a8e8a7b, and in two runs of 2026-12-07, LOG), rounded outward; the 9.396e-3 of `results/locked/trt-block.json` is the benchmark input's. The engine file is fixed by its SHA-256 and the inputs by their seed, so a rerun should print the same figure; the band leaves 10 % for a different order of additions inside the engine, and an error of another size is not taken for the recorded one. The exact verdict and the band were set on 2026-12-13, after a review of the split and before any host run of it. No exception counts as the expected failure (`raises=()`): any other failure, a missing engine included, fails the test, and a pass fails the suite (strict XPASS), so an engine that comes to pass is noticed. The checks and their limits are unchanged. T13.8 to T13.11 (2026-12-13) check the second block engine of SPEC 15's amendment of 2026-12-13: T13.8 and T13.11 run anywhere, CI included; T13.9 needs torch, `onnx` and `onnxscript` (the `trt` group; it skips when one of them cannot be imported); T13.10 needs the GPU host with the `trt` group, as T13.5.

| # | Check | Pass |
|---|---|---|
| T13.1 | FLOP counts and GEMM shapes of the block | the values of SPEC 15 (412 316 860 416 for the block, 68 719 476 736 for the attention) |
| T13.2 | the block rule of SPEC 15 (check 1) on hand-made error figures | twice the control's maximum and RMS error passes, anything above fails; inf or NaN fails; a control above 2^-5 (maximum) or 2^-9 (RMS) fails the check as a control failure |
| T13.3 | the kernel-name screen of SPEC 15 (check 3) on hand-made names | names with `at::`, `pytorch_flash::`, `cunn_` or `fmha_cutlass` are PyTorch's; TensorRT's (`__myl_…`, `_gemm_mha_v2…`, `sm80_xmma_gemm_…_trt`) and cuBLAS's are not |
| T13.4 | `block_forward` in fp64 against a loop implementation in Python floats (`math.erf`, explicit sums, a max-subtracted softmax), B 2, S 5, H 2, D 4, f 16, seed 13004 | every output within 1e-10 |
| T13.5 | the block engine in `models/trt-block/` (or `$CK_TRT_DIR`): present, built from the ONNX file beside it (its SHA-256 in the engine's record), inputs and outputs `x`, `y` fp16 `[4, 2048, 1024]`; screen (`test_block_engine_kernels`): one call's kernels are listed and none is PyTorch's; accuracy (`test_block_engine`): its output for x of seed 13005 against the fp64 key, with `torch_eager` as control | screen: SPEC 15 check 3. Accuracy: SPEC 15 check 1, expected to fail (`xfail(strict=True)`) with exactly the recorded verdict: the control valid and one reason, the RMS error above twice the control's (on the benchmark input 2.72 times, limit 2; the largest error 1.88 times, within) |
| T13.6 | the attention engine: inputs `q`, `k`, `v` and output `o`, fp16 `[4, 16, 2048, 64]`; screen (`test_attention_engine_kernels`): kernels as T13.5; accuracy (`test_attention_engine`): q, k ~ N(0, 2) and v ~ N(0, 1) of seed 13006, against `F.scaled_dot_product_attention` in fp64 | screen: kernels as T13.5. Accuracy: SPEC 5's tolerance, `3e-3 + 3e-3·|ref|`, expected to fail (`xfail(strict=True)`) with finite outputs and a largest error between 1.015e-2 and 1.241e-2 (recorded: 1.128e-2 on this test's inputs, printed in `results/tests-python.txt` as written at a8e8a7b; 9.396e-3 on the benchmark input) |
| T13.7 | `results/locked/trt-block-build.json` and `trt-block.json` as committed, and `results/locked-sm89/trt-block.json`, the parts of the `sm_89` build (SPEC 12, amendment of 2026-12-07), with its trace | build status `ok` with no parser error for both engines; versions recorded; `iters` 50 and ordered quartiles in every row; the block verdict and the `trt` block row's `checked` equal the rule of SPEC 15 applied to the recorded errors; every `trt` row lists kernels and none is PyTorch's; clocks before and after at the locked clock and 6251 MHz, clock-event counters recorded (T7.4, T7.7); the trace `gpu-trace-trt-block.json` has no throttled sample |
| T13.8 | the screen of SPEC 15's amendment of 2026-12-13 (check 2) on hand-made kernel names and lists | a name with `gemm`, `matmul`, `mma` or `mha` (any case) is a matrix-product kernel, others are not; fp32 accumulation is stated by xmma names whose second type group ends in `f32` (`f16f16_f16f32_f32`, `f32f32_tf32f32_f32`) and by `s<digits>gemm` and `sgemm`, not by `f16f16_f16f16_f16`, `h16816gemm`, `_gemm_mha_v2_…` or a Myelin name with `Matmul`; a list passes only with no PyTorch kernel, every matrix-product kernel stating fp32 accumulation and at least four launches of them, and an empty list fails |
| T13.9 | the products of the exported graphs (SPEC 15, amendment of 2026-12-13): the block with `product_dtype=torch.float32` and the fp16 block, B 2, S 8, H 2, D 4, f 16, weights and input of seed 13009 in fp16, exported as `build-f32acc` exports (dynamo, opset 18), read with `products` | fp32 block: at least six MatMul or Gemm nodes, every input and output of each fp32, graph input `x` and output `y` fp16; fp16 block: its MatMul nodes fp16 (the check can fail); `block_forward` with `product_dtype=torch.float32` returns y and every stored tensor of the block (h, q, k, v, the attention output, the second LayerNorm's output, the GELU output) in fp16 |
| T13.10 | the second block engine in `models/trt-block-f32acc/` (or `$CK_TRT_F32ACC_DIR`): present, built from the ONNX file beside it (its SHA-256 in the engine's record), inputs and outputs `x`, `y` fp16 `[4, 2048, 1024]`; its output for x of seed 13010 against the fp64 key, with `torch_eager` as control; one call's kernels | SPEC 15 check 1 with the first engine's factor and bounds, and the screen of the amendment (no PyTorch kernel, every matrix-product kernel stating fp32 accumulation, at least four launches) |
| T13.11 | `results/locked-sm89/trt-block-f32acc-build.json`, `trt-block-f32acc.json` and `gpu-trace-trt-block-f32acc.json` as committed | build status `ok`, no parser error, inputs and outputs fp16, `tf32` recorded, at least six products, all fp32; the run's engine SHA-256 equals the build record's; rows `trt_f32acc` and `torch_eager` with `iters` 50 and ordered quartiles; the verdict equals SPEC 15's rule applied to the recorded errors, `screen` equals the screen applied to the engine row's recorded kernels, `accuracy_valid` equals the verdict and `checked` equals the verdict and the screen together; clocks before and after at the locked clock and 6251 MHz, clock-event counters recorded; the trace has no throttled sample and every busy sample at the locked clock and 6251 MHz |

## 14. Nemotron Nano 2 on the L4 (SPEC 16)

`tests/py/test_llm.py` (T14.1 to T14.5), `tests/py/test_results_table.py` (T14.6) and `tests/py/test_llm_results.py` (T14.7). T14.1 to T14.6 run anywhere, CI included: the modules under `llm/` that they test use the standard library only. T14.7 reads the committed files of `results/nemotron/` and fails while they are missing. Seeds are not needed: every input is written out in the test.

| # | Check | Pass |
|---|---|---|
| T14.1 | GSM8K scoring (`llm/gsm8k.py`) on hand-made items: the reference after the last `####`, commas removed (`#### 1,234` gives `1234`); the prediction from the last `\boxed{…}` with nested braces matched (`\boxed{\frac{3}{4}}` gives `4`, the last number inside), else the last number of the whole response; thousands commas, a minus sign and a decimal part; no number gives no prediction; equality as decimals (`18.00` = `18`, `18.5` ≠ `18`); the two messages of SPEC 16 (`/no_think`, the instruction, a blank line, the question); the summary counts (right, accuracy, cut at the token limit, no prediction) | values worked out in the test |
| T14.2 | the Q2 verdict (`gsm8k.compare`) on hand-made paired rows: the four paired counts; a drop of 26 items passes and 27 fails; FP8 ahead passes; the 95 % interval `d ± 1.96·√(b + c − (b − c)²/n) / n` in points, on counts worked out by hand; rows that do not pair (other indices or references) are an error; the repeat comparison (`--repeat`) counts the items whose verdict differs and the identical responses | values worked out in the test |
| T14.3 | Q1 metrics (`llm/metrics.py`): server-sent events parsed from hand-made lines (a JSON `data:` line, `data: [DONE]`, a usage-only event, blank and comment lines); per request, TTFT = t1 − t0 and decode speed = (tokens − 1) / (t2 − t1); per level, TTFT median, 10th and 90th percentile by SPEC 6's index rule, the median decode speed, output throughput = tokens / (last end − first start), and `checked` false when one request has another status, finish reason or token count; the largest running and waiting counts from Prometheus text with labels, a counter read with or without `_total` | values worked out in the test |
| T14.4 | Q3 (`llm/capacity.py`): layer counts from `hybrid_override_pattern` (Nemotron: 27 Mamba, 4 attention, 25 MLP; Qwen3-8B: 36 attention); bytes per token and per request for the two pinned configurations (Qwen3-8B 147 456 per token; Nemotron 16 384 per token and 143 548 416 per request) and a hand-made one; the figures from log lines in vLLM 0.35.0's wording (weights, the profiled pool, the committed pool and its blocks (SPEC 16, amendment of 2026-12-13), pool tokens, concurrency at the model length), a missing line an error; C the integer part of the concurrency; the check of C (passes when the running count reaches K with no preemption and every output complete; fails otherwise) and of C + 1 (shows the limit when the running count stays at most C or a preemption occurs); the control (pool within 1 % and equal C passes) | values worked out in the test |
| T14.5 | prompts (`llm/prompts.py`) with a fake tokenizer: each prompt has exactly the asked number of token ids, prompt i starts with question `start + i`, questions joined by a blank line; too little text is an error | values worked out in the test |
| T14.6 | the three tables of SPEC 16 in `scripts/results.py` (section 11), on a temporary results directory: `[X]` for missing files and levels; a level with `checked: false` shows `[X]`; the FP8 rows show numbers only when `q2-verdict.json` has `passed: true`, and `[X]` with "FP8 outside Q2's limit: not shown" when it is false; the Q2 rows (right of 1319, accuracy, cut, drop and verdict); the Q3 rows (MiB per request from the configuration and from vLLM, C and whether it was verified) and the control row; TensorRT-LLM's rows say "(not completed)" when `trtllm.json` says so, for each checkpoint by its own status when the record gives one (added on 2026-12-14, after BF16 failed to start and FP8 ran; ff647ec), and the File cell of a checkpoint that did not complete names `trtllm.json`, the record that holds its result (added on 2026-12-14 in review: the cell named `q1-trtllm-nemotron-bf16-*.json`, which does not exist) | values worked out in the test |
| T14.7 | `results/nemotron/` as committed: in every Q1 file each level has 8, 32 or 128 timed requests and its `checked` equals T14.3's check applied to its recorded requests; the locked files' clocks before and after read 810 and 6251 MHz, and their traces have no throttled sample and every busy sample at 810 and 6251 MHz; every Q1 and Q2 file records the clocks and clock-event counters before and after; each Q2 file has 1319 items with indices 0 to 1318, and its `correct` fields equal T14.1's scorer applied again to its responses and references; `q2-verdict.json` equals T14.2's rule applied to the two files; in each Q3 file C is the integer part of the recorded concurrency, the bytes per request equal T14.4's for its configuration, and `verified` equals the checks applied to the recorded samples; the control's verdict equals T14.4's rule on the two recorded runs. Added on 2026-12-14, after the runs, when a review found the test covered only the four vLLM Q1 files, the two Q2 files of the verdict and the ten dummy-weight Q3 files: "every Q1 file" includes TensorRT-LLM's two FP8 files, the locked one and its trace held to the same clocks, and every Q1 file has its trace and summary; "each Q2 file" includes the BF16 repeat, and `q2-repeat.json` equals T14.2's repeat comparison of the two BF16 files; "each Q3 file" includes the control (`meta.weights` dummy for the ten, real for the control), with its own C, bytes and `verified` checked as in the others; vLLM's bytes per request equal the committed pool divided by the concurrency; the check of C takes an `outputs_ok` recomputed from the recorded answers (K of them, each HTTP 200 with 16 completion tokens), not the recorded flag, and the check of C + 1 has C + 1 answers; the control's recorded pool ratio and both C equal T14.4's. Added checks only; no expected value changed | as stated |
