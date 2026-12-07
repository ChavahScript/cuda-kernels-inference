# Kernel notes

How each kernel in `kernels/` works and why it is written that way. The requirements are in [SPEC.md](SPEC.md), the checks in [TESTING.md](TESTING.md); every number cited here is in a file under `results/` and is not repeated in this file.

## Conventions

- Row-major matrices, fp16 storage with fp32 arithmetic. Shared helpers (warp and block reductions, fp16 load and store) are in `kernels/common.cuh`.
- Kernels with one block per row (softmax, LayerNorm) use `ck_row_threads(cols)` threads: one per element up to 256, always whole warps, because the warp shuffles need all 32 lanes.
- `ck_block_sum` / `ck_block_max` reduce inside a warp with `__shfl_xor_sync`, publish one value per warp in shared memory, and reduce those with one more warp reduction. The order of additions is fixed, so the result of a block does not change from call to call.

## Reduction (SPEC 1), `kernels/reduce.cu`

Two passes. Pass 1 launches `min(ceil(n / 1024), 4096)` blocks of 256 threads; each thread keeps four accumulators and walks the input with a stride of the whole grid, so a warp reads 128 consecutive bytes per load. Each block writes one partial sum to the workspace. Pass 2 is one block of 1024 threads that adds the partials. There is no `atomicAdd`: the grid size depends only on `n`, so every call adds the same numbers in the same order, and the result is bitwise reproducible (T1.5). The workspace is `4 * blocks` bytes; `n = 0` is a `cudaMemsetAsync` of four zero bytes. With 4096 blocks and four accumulators a thread adds at most `n / (4096 * 256 * 4)` terms per accumulator (64 at `n = 2^28`), which is what keeps the error inside SPEC 1's `1e-5 * sum|x|`.

## Softmax (SPEC 2), `kernels/softmax.cu`

One block per row, three passes over the row by the same threads: maximum, sum of `exp(x - max)`, outputs `exp(x - max) / sum`. Subtracting the maximum keeps every exponent at or below 0, so large inputs cannot overflow; `exp(-inf - max)` is exactly 0, which gives the exact zeros of masked entries. The row is read three times from global memory, but the second and third reads come from the L2 cache (a row is at most 256 KiB, and only a few rows are in flight), so DRAM sees one read and one write per element, which is what SPEC 2's byte count credits. fp16 data is converted on load and rounded once on store.

`ck_softmax_f32_in_place` is the same kernel with `x == y`. It is safe because every thread writes only the elements it has already read, after the barrier that ends the sum pass. The public functions reject `x == y` as SPEC 2 says; the naive attention uses the in-place entry point.

## LayerNorm (SPEC 3), `kernels/layernorm.cu`

One block per row. Pass 1: mean (sum divided by `cols`; dividing rather than multiplying by `1/cols` keeps the mean of a constant row exact, which T3.3 checks bit for bit). Pass 2: biased variance as the mean of squared deviations from that mean. The one-pass `E[x^2] - E[x]^2` formula is not used: with values near 1000 in fp32 it loses the variance entirely (the `offset` inputs of T3.2 exist to catch that). Pass 3: `(x - mean) * rsqrt(var + eps) * gamma + beta`, one rounding at the end for fp16.

## GEMM ladder (SPEC 4), `kernels/gemm.cu`

All versions: `C[M][N] = A[M][K] * B[K][N]`, fp16 in, fp32 accumulate and output. The product of two fp16 numbers is exact in fp32, so versions 1-3 differ from the exact answer only by the rounding of the additions.

- **v1 naive.** One thread per element of C, 16 x 16 threads per block. Every operand comes from global memory; a warp's 32 threads read 32 consecutive elements of B per step, but each reads its own row of A, which the L1 cache absorbs. This is the baseline.
- **v2 shared-memory tiles.** A block owns a 32 x 32 tile of C and walks K in steps of 32: each thread loads one element of the A tile and one of the B tile into shared memory (zero outside the matrix), the block synchronises, every thread does 32 fused multiply-adds from shared memory, and the block synchronises again before the tiles are overwritten. Global loads fall by 32x compared with v1.
- **v3 register blocking.** Block tile 128 x 128 with K step 8; 256 threads, each owning 64 outputs (8 x 8) kept in registers. For each `k` a thread reads 8 values of A and 8 of B from shared memory and does 64 FMAs, so the ratio of FMAs to shared-memory reads is 4 instead of 1. Thread `(ty, tx)` owns rows `ty + 16 i` and columns `tx + 16 j` (interleaved, not contiguous) so that the 32 lanes of a warp read 32 different banks. The A tile is stored transposed (`[k][row]`) with 4 floats of padding so that the stores do not conflict either.
- **v4 tensor cores (WMMA).** Block tile 128 x 128, K step 32, 8 warps in a 2 x 4 grid, each warp owning a 64 x 32 piece of C as 4 x 2 accumulator fragments of 16 x 16. Per K step the block stages 128 x 32 of A and 32 x 128 of B as fp16 in shared memory (padded by 8 halves); each warp loads its fragments and issues `mma_sync` for every pair. If `K` and `N` are multiples of 8 the staging uses 16-byte loads (the fast path); otherwise element loads with bounds checks (the general path, tested on `17 x 33 x 65`, `127 x 129 x 255` and more). Fragments inside C with `N % 8 == 0` are stored straight to global memory; edge fragments go through a 16 x 16 staging area in shared memory and are copied with bounds checks. There is no `cp.async` pipeline and no swizzle (PLAN, "Not done"), which is the main reason the result is below cuBLAS.

## Attention (SPEC 5), `kernels/attention.cu`

- **Naive.** Three kernels. `scores_kernel` computes `0.125 * dot(Q_i, K_j)` (or `-inf` above the diagonal when causal) for every pair into an fp32 workspace of `B*H*S*S` floats; the fp32 softmax of `softmax.cu` runs in place on the rows; `pv_kernel` computes `O = P * V`, stopping at the diagonal when causal (the masked probabilities are exactly 0). The S x S matrix is written and read from global memory twice, which is what makes it slow at large S.
- **Fused.** One kernel, 256 threads per block as a 16 x 16 grid, 64 query rows per block, 64 keys per step, `D = 64`. Per key tile: stage K and V (fp16) in shared memory; each thread computes a 4 x 4 piece of the 64 x 64 score tile; the row maximum and row sum are shuffles over the 16 lanes that share a row; the running maximum `m`, running denominator `l` and the 4 x 4 piece of the output are updated with the factor `exp(m_old - m_new)`; the probabilities go through a shared tile (fp32, not rounded to fp16) and are multiplied with V. At the end the output is divided by `l` once. If every score of a row so far is masked (`m = -inf`), the update is skipped, because `exp(-inf - -inf)` is NaN. With the causal mask, key tiles that start after the block's last query row are not visited. Everything is on CUDA cores; tensor cores in this kernel are out of scope (PLAN).
- P is **not** rounded to fp16 before `P * V` (SPEC 5 asks the builder to say); that makes the fused kernel slightly more accurate than a version that rounds, at no cost on CUDA cores.

## Benchmarks and profiling

`bench/bench_util.h` has the timer (CUDA events, 10 warm-up calls, 50 timed calls, median, p10, p25, p75 and p90, optional 128 MiB L2 flush outside the event pair) and the writer of the JSON result files of SPEC 10, which also records the clocks and the clock-event counters before and after each run. `scripts/gpu_trace.sh` samples clocks, power, temperature and throttle reasons every 500 ms around a whole run, and `scripts/gpu_trace.py` summarises the trace and picks the locked clock (SPEC 6, amendment of 2026-12-06). Every benchmark checks one output against its key in the same process and writes `"checked"`; `scripts/results.py` hides a row whose check failed. `bench/profile_kernel.cu` runs one kernel version at its SPEC 8 shape inside an NVTX range, which `scripts/profile.sh` hands to Nsight Compute.

## What the measurements say

All figures are in `results/`; the commands that write them are in SPEC 10 and in `LOG.md`.

- **Memory-bound kernels.** At the shapes README uses (`8192x4096`) softmax and LayerNorm run at roughly the copy bandwidth of the card (`results/softmax.json`, `results/layernorm.json`, field `pct_copy`), and `results/ncu/summary.json` shows DRAM throughput above 90 % of peak for them. The shapes with an output smaller than the L2 cache exceed 100 % because their writes are not drained inside the timed call (SPEC 7, rows marked `output_fits_l2`). The reduction is held to the read bandwidth (`pct_read`).
- **Long rows.** Softmax fp32 at `2048x32768` is far from the copy bandwidth (`results/softmax.json`): a block of 256 threads owns a 128 KiB row and reads it three times. This is a known limit of the one-block-per-row design, not tuned away.
- **GEMM.** v1 to v3 use CUDA cores only and stay at a small share of cuBLAS, which uses tensor cores (`results/gemm.json`); the ladder shows how much each idea buys on CUDA cores (shared tiles, then register blocking). v4 uses tensor cores through WMMA and reaches a large share of cuBLAS at some shapes and a smaller one at others (`pct_cublas`); `results/ncu/summary.json` has the tensor-pipe utilisation of v4 next to cuBLAS's (`tensor_pipe_pct_of_peak`), which says how much of the remaining gap is the tensor pipe sitting idle between loads (no `cp.async` pipeline). Clocks are unlocked and the card throttles under sustained tensor-core load (clock fields in `results/gemm.json`), so a ratio at one shape is a ratio at that moment's clocks.
- **Attention.** The fused kernel is much faster than the naive one and far below PyTorch's FlashAttention path, which runs on tensor cores (`results/attention.json`, `results/attention-torch.json`, the `backend` field of the latter). Causal tile skipping roughly halves the fused time at `B=4, H=16, S=2048` (`meta.t57_*` in `results/attention.json`).
