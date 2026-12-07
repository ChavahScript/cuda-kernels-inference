# Specification

This file says what every part of the repository must do, what it is checked against and how every number is measured. [TESTING.md](TESTING.md) lists the checks; [PLAN.md](PLAN.md) the order of work and what is not done; [DATA.md](DATA.md) the model files. Section numbers never change: code, tests and results cite them.

Conventions used everywhere:

- `u32 = 2^-24` is the unit roundoff of fp32, `u16 = 2^-11` that of fp16.
- All matrices are **row-major** and densely packed (leading dimension = number of columns) unless a section says otherwise.
- `ref` means the answer key computed in **fp64** from the *same* fp16/fp32 inputs that the kernel received (inputs are generated in their final dtype first, then upcast for the key). A tolerance `atol + rtol·|ref|` is checked per element.
- Random inputs come from a seeded generator named in the test. Seeds are fixed in [TESTING.md](TESTING.md); a test never re-rolls a seed after a failure.
- The target is one NVIDIA L4 (Ada, compute capability 8.9, 24 GB), compiled for `sm_89` only.
- An unmeasured number is `[X]`. A fact that a builder must confirm on the machine is marked `CHECK:`; the builder replaces it with what was found, in the same commit as the code that depends on it.

## 0. The C API

All kernels are reached through one C header, `kernels/ck.h`, so that the benchmark mains, the CUDA tests and the Python binding (`py/ckernels.py`, `ctypes`) call the same functions. Rules:

- Every function takes **device pointers** and a `cudaStream_t` (passed as `void*`; `NULL` means the default stream) and returns an `int`: `0` on success, `CK_ERR_INVALID` (`-1`) for a bad argument (null pointer, a size `< 1` except where a section allows `0`), `CK_ERR_NOT_IMPLEMENTED` (`-2`) for a version that does not exist yet, or a positive `cudaError_t` from the launch.
- Functions are asynchronous: they enqueue work and return. They do not allocate memory, except where a section says so, and never synchronise the device.
- fp16 data is passed as `const void*` / `void*` holding IEEE binary16 (`__half`), so the header is plain C.
- Every kernel must be correct for **any** size within the limits of its section, not only for multiples of a tile. Fast paths for aligned sizes are allowed if the general path stays and is tested.

The library is built twice from the same sources: a static library for the C++ benchmarks and tests, and a shared library `libck.so` for `ctypes`.

## 1. Reduction (sum, fp32)

**Definition.** `ck_reduce_sum_f32(const float* x, int64_t n, float* out, void* workspace, size_t workspace_bytes, void* stream)` writes `out[0] = Σ_{i<n} x[i]` (one fp32 value in device memory). `n = 0` writes `0.0f`. `n` may be up to `2^31 − 1`. `ck_reduce_sum_f32_workspace_bytes(int64_t n)` returns the workspace size the call needs (may be 0); the caller allocates it once. The result must be deterministic: the same input and `n` give the same bits on every call (no floating-point `atomicAdd` on the final value; integer or per-block partials then a second pass are fine).

**Dtypes.** Input fp32, accumulation fp32, output fp32.

**Test shapes.** `n ∈ {0, 1, 2, 31, 32, 33, 255, 256, 257, 1000, 1023, 1024, 1025, 65537, 1 000 003, 2^24 + 3}`.

**Inputs and answer key.** Three input classes:

| Class | Values | Key | Check |
|---|---|---|---|
| `ones` | all `1.0f` | `n` | exact equality for `n ≤ 2^24` (every partial sum is an integer `≤ 2^24`, exact in fp32 in any order); for `n = 2^24 + 3`, see the tolerance paragraph |
| `ints` | `x[i] = (i mod 7)` | `Σ (i mod 7)` | exact equality for `n ≤ 2^22` (sum `< 2^24`, so every partial sum is exact in any order); tolerance below for larger `n` |
| `uniform` | uniform in `[-1, 1)`, seed per test | fp64 sum of the fp32 inputs | `|out − ref| ≤ 1e-5 · Σ|x_i| + 1e-30` |

**Tolerance and why.** A summation in which each input passes through at most `d` fp32 additions has error at most `d · u32 · Σ|x_i|` (to first order). `1e-5 · Σ|x_i|` allows `d ≤ 167`, which covers a grid-stride loop of up to ~128 elements per thread followed by a tree over ≤ 2^20 partials; a design with longer per-thread loops must use pairwise or Kahan accumulation per thread, or the test sizes will show it. The `ones` and `ints` classes are exact on purpose: a random-sign sum hides a dropped or doubled element, these do not. For `n = 2^24 + 3` with `ones` the check is `|out − (2^24+3)| ≤ 4` (fp32 spacing at 2^24 is 2, two roundings allowed).

**Benchmark shapes.** `n ∈ {2^24, 2^26, 2^28}` (64 MiB, 256 MiB, 1 GiB), `uniform`. Bytes moved = `4n` (the result is ignored). Metric: GB/s and % of copy bandwidth (section 7).

## 2. Row softmax (fp32 and fp16 input, fp32 accumulate)

**Definition.** For a `rows × cols` matrix `X`, `Y[r, c] = exp(X[r,c] − m_r) / Σ_j exp(X[r,j] − m_r)` with `m_r = max_j X[r,j]` (numerically stable form). Functions:

- `ck_softmax_rows_f32(const float* x, float* y, int rows, int cols, void* stream)`
- `ck_softmax_rows_f16(const void* x, void* y, int rows, int cols, void* stream)` — input and output fp16, all arithmetic (max, exp, sum, division) in fp32, one rounding to fp16 at the end.

Limits: `1 ≤ rows ≤ 2^20`, `1 ≤ cols ≤ 65536`. `x` and `y` may not alias. Entries may be `-inf` as long as each row holds at least one finite value; such entries give exactly `0`. Rows of only `-inf`, NaN and `+inf` inputs are out of contract (not tested).

**Test shapes** (`rows × cols`): `1×1, 1×7, 3×1000, 5×1023, 128×1024, 64×4097, 1×32768, 2×65536, 4096×128, 333×333`.

**Inputs.** `normal`: N(0, 1). `large`: N(0, 1) plus `+1e4` on one random column per row for fp32 and N(0,1)·`8e3` clipped to ±6e4 for fp16 — any version without the max subtraction overflows to `inf`/NaN here. `masked`: `normal` with ~50 % of entries set to `-inf` (never all of a row). Seeds in TESTING.

**Answer key.** PyTorch `torch.softmax(x.double(), dim=-1)` in the Python tests; an fp64 host loop in the CUDA tests. Both from the same inputs.

**Tolerance and why.** fp32: `atol = 1e-6`, `rtol = 1e-5`. Each output is a quotient of an `exp` (CUDA `expf`, max error 2 ulp, or `__expf` if the builder chooses it and the test still passes) and a sum of `cols` positive terms whose relative error is at most `~cols·u32`; for `cols = 65536` with a tree sum the depth is ≤ 17, giving relative error `≲ 2e-6`; `1e-5` leaves a factor 5. fp16: `atol = 1e-4`, `rtol = 2e-3`: the final rounding alone is `≤ u16·|ref| ≈ 4.9e-4·|ref|`, the fp32 work adds `< 1e-5`. Also checked: every row of `Y` sums to `1` within `cols·u16 + 1e-3` (fp16) or `1e-5` (fp32) — catches a missing normalisation that per-element checks on tiny values can miss.

**Benchmark shapes.** `8192×1024`, `8192×4096`, `2048×32768`, `65536×256`, both dtypes, `normal`. Bytes moved = `2·rows·cols·sizeof(dtype)` (read once, write once; a kernel that reads twice is still credited with the minimum, which is the honest way to compare). Metric: GB/s and % of copy bandwidth.

## 3. LayerNorm forward (fp32 and fp16)

**Definition.** Over the last dimension of a `rows × cols` matrix: `μ_r = (1/cols) Σ_j x[r,j]`, `σ²_r = (1/cols) Σ_j (x[r,j] − μ_r)²` (biased, as PyTorch), `y[r,c] = (x[r,c] − μ_r) / sqrt(σ²_r + eps) · γ[c] + β[c]`. Functions:

- `ck_layernorm_f32(const float* x, const float* gamma, const float* beta, float* y, int rows, int cols, float eps, void* stream)`
- `ck_layernorm_f16(const void* x, const void* gamma, const void* beta, void* y, int rows, int cols, float eps, void* stream)` — `x, γ, β, y` fp16; statistics and arithmetic in fp32; one rounding at the end.

Limits: `1 ≤ rows ≤ 2^20`, `1 ≤ cols ≤ 65536`, `eps > 0` (tests use `1e-5`). The variance must be computed by two passes over the row or by Welford/Chan merging. The one-pass `E[x²] − E[x]²` formula is forbidden: the `offset` inputs below catch it.

**Test shapes.** `1×1, 1×7, 3×1000, 5×1023, 128×768, 64×4097, 2×65536, 4096×128, 333×333`.

**Inputs.** `normal`: x ~ N(0,1), γ ~ N(1, 0.1), β ~ N(0, 0.1). `offset`: x ~ 1000 + N(0,1) for fp32 and 100 + N(0,1) for fp16, same γ, β. `constant`: every x in a row equals 0.5 (σ² = 0). Every partial sum of 0.5s is exact in fp32 for `cols ≤ 65536`, so μ = 0.5 exactly, `x − μ = 0` and `y = β` exactly (fp32), or β exactly (fp16, since β is already fp16). Checked with exact equality.

**Answer key.** `torch.nn.functional.layer_norm(x.double(), (cols,), γ.double(), β.double(), eps)` in Python; an fp64 two-pass host loop in the CUDA tests.

**Tolerance and why.** fp32 `normal`: `atol = 1e-4`, `rtol = 1e-4`; the error of a two-pass fp32 computation is a few ulp of the normalised value (`~1e-6`). fp32 `offset`: `atol = 5e-3`, `rtol = 1e-3`: the mean of values near 1000 carries error of about `log2(cols)·u32·1000 ≈ 1e-3` in the worst realistic case, which divided by σ = 1 enters y directly; the forbidden one-pass formula errs by `≥ 0.0625/σ²` in the variance (fp32 spacing at 1e6) and fails this check by a wide margin. fp16 (both classes): `atol = 2e-3`, `rtol = 2e-3`: output rounding `≤ u16·|ref| ≈ 4.9e-4·|ref|` plus the fp32 work.

**Benchmark shapes.** `8192×768`, `8192×1024`, `8192×4096`, `2048×16384`, both dtypes, `normal`. Bytes moved = `2·rows·cols·sizeof(dtype) + 2·cols·sizeof(dtype)` (x, y, γ, β). Metric: GB/s and % of copy bandwidth.

## 4. GEMM ladder: C = A·B, fp16 inputs, fp32 accumulate

**Definition.** `C[i,j] = Σ_k A[i,k]·B[k,j]`, `A` is `M×K` fp16, `B` is `K×N` fp16, `C` is `M×N` **fp32**, all row-major. No α/β (C is overwritten). One function with a version argument:

`ck_gemm_f16f32(int version, const void* A, const void* B, float* C, int M, int N, int K, void* stream)`

Limits: `1 ≤ M, N, K ≤ 16384`. Pointers are at least 256-byte aligned (cudaMalloc); sizes are arbitrary.

| Version | Name | Must do | Must not do |
|---|---|---|---|
| 1 | `naive` | one thread per C element; loads from global memory; fp16→fp32 conversion, fp32 FMA | use shared memory |
| 2 | `smem_tiled` | square tiles of A and B staged in shared memory (tile size a named constant, e.g. 32), one output per thread | register blocking |
| 3 | `reg_blocked` | each thread computes a `TM×TN` block of C (e.g. 8×8) from shared tiles, accumulators in registers; block tile e.g. 128×128×8 or ×16 | tensor cores |
| 4 | `tensor_core` | tensor cores: WMMA (`nvcuda::wmma`, 16×16×16, fp16 in, fp32 accumulate) or `mma.sync` PTX; shared-memory staging; edges handled by zero-filling partial tiles in shared memory | read outside A or B |

Versions 1–3 compute products in fp32 (the product of two fp16 values is exact in fp32: 11 + 11 significant bits ≤ 24). Each version is its own `__global__` function in `kernels/gemm.cu`, written to be read: named tile constants, one comment per stage, no macros that hide indexing.

**Test shapes** (`M×N×K`): `1×1×1, 16×16×16, 17×33×65, 64×64×8, 127×129×255, 256×256×256, 513×257×1023, 1000×1000×1000, 1×4096×4096, 4096×1×64, 2048×2048×2048`. Every version runs every shape.

**Inputs and answer key.**

| Class | Values | Key | Check |
|---|---|---|---|
| `small_int` | A, B entries uniform in `{-2,…,2}` (exact in fp16) | fp64 host loop | **exact equality** for `K ≤ 1024`: every partial sum is an integer of magnitude `≤ 4K ≤ 4096 < 2^24`, so any order of fp32 additions is exact. Catches every indexing, edge and tile-boundary error |
| `uniform` | uniform in `[-1, 1)`, rounded to fp16 | fp64 host loop (shapes up to `1000³`) and cuBLAS (all shapes) | bound below |

cuBLAS key: `cublasGemmEx` with `CUDA_R_16F` A and B, `CUDA_R_32F` C, `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT`. Because cuBLAS is column-major, row-major `C = A·B` is computed as column-major `Cᵀ = Bᵀ·Aᵀ`: `cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, N, A, CUDA_R_16F, K, &zero, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)`. The test first checks cuBLAS itself against the fp64 key on the small shapes, so a wrong call cannot become the answer key.

**Tolerance and why.** `uniform` against fp64: `|C − ref| ≤ γ · Σ_k |A[i,k]|·|B[k,j]|` with `γ = 2·K·2^-22`. Products are exact; only the K accumulations round. For fp32 accumulation the classical bound is `K·u32·Σ|a||b|`; tensor-core accumulation on this generation may align and truncate addends inside the MMA unit with fewer bits than IEEE fp32, so the bound is widened to `2^-22` per step and doubled. It is a rigorous bound, so a pass means "no element is worse than worst-case rounding", not "close to cuBLAS". Against cuBLAS the test also records (not checks) `max|C − C_cublas| / max|C_cublas|` into the test output, so the reader can see how close each version is.

**Benchmark shapes.** Square `1024, 2048, 4096, 8192`, and `M=8192, N=8192, K=1024`, plus `4096×4096×4095` (not a multiple of any tile) for versions 3 and 4 and cuBLAS. Version 1 is timed only up to 4096 (it is slow; still timed, still reported). Metric: TFLOP/s = `2·M·N·K / t`, and **% of cuBLAS** = cuBLAS time / version time on the same shape in the same run.

## 5. Attention forward: naive and fused (online softmax)

**Definition.** Inputs `Q, K, V` of shape `[B, H, S, D]` fp16, contiguous, `D = 64`. Output `O` `[B, H, S, D]` fp16. For each batch `b` and head `h`: `P = softmax(scale · Q·Kᵀ + mask)` row-wise, `O = P·V`, with `scale = 1/sqrt(D) = 0.125`. If `causal = 1`, `mask[i, j] = -inf` for key index `j > i` (query `i`, both indexed `0…S−1`; queries and keys have the same length, so every row keeps at least the diagonal). Functions:

- `ck_attention_naive_f16(const void* q, const void* k, const void* v, void* o, int B, int H, int S, int causal, float* workspace, void* stream)` — three steps: scores `scale·Q·Kᵀ` (+mask) written in fp32 to `workspace` `[B·H, S, S]`, row softmax in place (section 2's fp32 kernel may be reused), then `O = P·V` with fp32 accumulation, rounded to fp16. `ck_attention_naive_workspace_bytes(B, H, S)` = `4·B·H·S·S`.
- `ck_attention_fused_f16(const void* q, const void* k, const void* v, void* o, int B, int H, int S, int causal, void* stream)` — one kernel, FlashAttention style: a thread block owns a tile of `Br` query rows of one `(b, h)`; it loops over tiles of `Bc` keys, keeps the running row maximum `m`, running denominator `ℓ` and an unnormalised fp32 output accumulator, rescales them by `exp(m_old − m_new)` when the maximum grows, and divides by `ℓ` once at the end. The `S×S` score matrix never exists in global memory. With `causal`, key tiles entirely above the diagonal are skipped (not computed and masked). Arithmetic for the scores and the accumulator is fp32; whether `P` is rounded to fp16 before `P·V` is the builder's choice and must be stated in a comment and in README (it affects the error, covered by the tolerance). Tensor cores are optional for this version (see PLAN, "Not done").

Limits: `1 ≤ B·H ≤ 1024`, `1 ≤ S ≤ 8192`, `D = 64` only (the C API of section 0 has no head-dimension argument, so a different `D` cannot be passed; every other limit returns `CK_ERR_INVALID`). `S` need not be a multiple of `Br` or `Bc`.

**Test shapes** (`B, H, S`), each with `causal ∈ {0, 1}`: `(1,1,1), (1,1,2), (1,2,17), (2,4,128), (1,3,200), (1,1,257), (2,8,1000), (1,2,2048)`.

**Inputs.** `normal`: Q, K, V ~ N(0,1) rounded to fp16. `peaked`: Q, K ~ N(0, 3²) — large scores, so a missing max subtraction or a missing rescale overflows or drifts. Exact check: with `causal = 1`, row 0 of every head equals `V[b,h,0,:]` exactly (a softmax over one key is exactly 1).

**Answer key.** Python: `torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=bool(causal))` (scale defaults to `1/sqrt(64)`); the same call on the fp16 tensors (PyTorch's own fp16 kernel) is recorded beside it for comparison, not used as the key. CUDA tests: an fp64 host loop for shapes with `B·H·S² ≤ 2^22`.

**Tolerance and why.** `|O − ref| ≤ 3e-3 + 3e-3·|ref|` for both versions and both input classes. Each output is a convex combination of fp16 values of V, so `|ref| ≤ max|V|`. Error sources: the fp16 output rounding (`≤ u16·|ref| ≈ 4.9e-4·|ref|`), rounding `P` to fp16 if the builder does so (relative error `u16` on each weight, summing to at most `u16·max|V|` ≈ `4.9e-4·max|V|`, with max|V| ≈ 4.5 for N(0,1) at these sizes ⇒ `≤ 2.2e-3`), and fp32 work (`< 1e-5`). The sum of the bounds is below `3e-3 + 3e-3·|ref|`.

**Benchmark shapes.** `B = 4, H = 16, D = 64`, `S ∈ {512, 1024, 2048, 4096}`, `causal ∈ {0, 1}`; naive up to `S = 4096` (workspace `4·64·4096² = 4 GiB` fits; if it does not, the row says so). FLOPs counted as `4·B·H·S²·D` for non-causal and `2·B·H·S²·D` for causal (the convention of the FlashAttention papers; the softmax is not counted). Metric: TFLOP/s. The same shapes are timed for `torch.nn.functional.scaled_dot_product_attention` on fp16 inputs (PyTorch picks its backend; the backend is recorded) as an outside reference.

## 6. Benchmark method

- **Timer.** CUDA events recorded on the kernel's stream immediately around one call. One event pair per iteration.
- **Warm-up.** 10 calls, not timed. Then `N = 50` timed calls (GEMM v1 at 4096 and naive attention at S = 4096: `N = 10`). Reported: median, 10th, 25th, 75th and 90th percentile, in ms, and `N`. Percentile `q` is the element at index `⌊q·(N − 1) + 0.5⌋` of the sorted times (`stats_of` in `bench/bench_util.h`, TESTING T7.5); `bench/attention_torch.py` follows the same rule except for its median, which is the mean of the two middle times. The 25th and 75th percentiles were added on 2026-12-06 (the earlier result files have only the 10th and 90th). The **spread** of a number is the interquartile range of its timed calls as a percentage of their median: `100·(p75 − p25) / median`.
- **Caches.** Before every timed call of a memory-bound kernel (sections 1–3, 7) a 128 MiB buffer is written with `cudaMemsetAsync` on the same stream, outside the event pair, so the L2 (48 MB on the L4, `CHECK:` with `cudaDeviceProp::l2CacheSize`) does not hold the input. GEMM and attention are timed without the flush (they are compute-bound at the benchmark shapes and reuse inputs by design); the result files say which.
- **Clocks.** Until 2026-12-06 clocks were not locked (that needs root and changes the machine); the kernel rows of README now come from a run with locked clocks (amendment below), and the unlocked runs are kept. Each result file records the SM clock, memory clock, temperature and power read by `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv` before and after the run (`clocks_before`, `clocks_after`), so throttling can be seen. Since 2026-12-06 it also records, before and after, the four clock-event counters `clocks_event_reasons_counters.sw_power_cap`, `.sw_thermal_slowdown`, `.hw_thermal_slowdown` and `.hw_power_brake_slowdown` in that order (`clock_events_before`, `clock_events_after`; microseconds since the driver loaded): their growth over a run is the time the driver held the clocks down for power or heat during it.
- **Derived metrics.** GB/s = bytes moved (as defined in each section) / median time, with `1 GB = 1e9 bytes`. TFLOP/s = FLOPs / median time / 1e12. % of copy = kernel GB/s / copy-kernel GB/s of section 7 at its largest size in the same results directory. % of read (reduction only) = kernel GB/s / read-kernel GB/s of section 7 at its largest size. % of cuBLAS = cuBLAS median / version median, same run.
- **Exclusivity.** Every timed or profiled run on the GPU host is wrapped as `flock /tmp/gpu-timing.lock <command>`.
- **No tuning after the fact.** A configuration (tile sizes, block sizes) is chosen, committed, then timed. If it is changed after timing, the earlier numbers stay in the results history (git) and LOG says why.

### Amendment of 2026-12-06: locked clocks

**Why.** Unlocked, the L4 boosts to 2040 MHz until its 72 W power limit pulls the SM clock down under sustained tensor-core work. `results/gemm.json` reads 2025 MHz before its run and 1620 MHz at 72.26 W after it, and cuBLAS at 4096³ has a 10th percentile of 1.90 ms against a median of 2.83 ms in that run. A number then depends on how long and how hard the card had been working, and a ratio between two kernels on when each was timed. A graphics clock that the card can hold under the heaviest benchmark removes that source of spread. The price: every number is measured at that clock, not at the boost clock, so locked numbers can be lower than unlocked ones.

**How.** On the GPU host, with the timing lock held so that no timed run is in flight: `flock /tmp/gpu-timing.lock sudo -n nvidia-smi -lgc F,F` fixes the graphics clock at `F` MHz, and `flock /tmp/gpu-timing.lock sudo -n nvidia-smi -lmc 6251,6251` fixes the memory clock at 6251 MHz (this L4 lists 6251 and 405 MHz, and `nvidia-smi -lmci` reports runtime memory-clock switching). Both hold until `sudo nvidia-smi -rgc` and `sudo nvidia-smi -rmc`, or a reboot. Nothing else is changed: persistence mode, the power limit and driver settings stay as they are. The lock applies to every process on the host, so the session that owns the host's schedule sets and resets it; while it is set, every timed run on the host runs at it.

**Choosing `F`** (written before the probe and before any locked number was seen):

1. An unlocked run of `scripts/bench_all.sh` under `scripts/gpu_trace.sh` (a sample of clocks, temperature, power, utilisation and clock-event reasons every 500 ms; summary by `scripts/gpu_trace.py summary`) gives `S`, the median SM clock over the samples in which the SW power cap is active (reason bit `0x4`).
2. `F` is the highest supported graphics clock at memory clock 6251 MHz (`nvidia-smi -q -d SUPPORTED_CLOCKS`) at or below `0.95·S` (`scripts/gpu_trace.py choose`). The 5 % margin is a convention for a card that runs hotter, or longer, than in that run. If no sample is power-capped there is no `S`; then the work stops and LOG says so.
3. Probe: with `F` locked, `bench_gemm` and `bench/attention_torch.py`, the two benchmarks that draw the most power, run under the trace. `F` is kept if no clock-event counter grows, no sample has a throttle reason active (SW power cap `0x4`, HW slowdown `0x8`, SW thermal `0x20`, HW thermal `0x40`, HW power brake `0x80`), and every sample with utilisation of at least 90 % is at `F`. Otherwise the next supported clock at or below `0.95·F` is probed, and the failed probe is kept.
4. The locked run of `scripts/bench_all.sh` is held to the same test (TESTING T7.7). If it fails, it is kept, reported as throttled, and the run is repeated at a lower `F`.

**Correction to steps 3 and 4 (same day, after the probe at 1545 MHz failed and before any probe passed).** The SW power cap counter does not measure throttling below a locked clock. In `results/locked/probe-1545/gpu-trace.csv` it grew in 106 half-second intervals in which the SM clock was at the locked 1545 MHz, no clock-event reason was active and the power was below the 72 W limit (66 to 67 W in most of them). Unlocked, its growth matched the samples with the power-cap reason (`results/unlocked/gpu-trace.json`: 220 such samples of 0.5 s, 110.8 s of growth). Under a lock it seems to count the time in which the power limit would keep the clock below the boost clock, which a lock already does (an explanation that was not tested further). Kept as a criterion, it would fail every clock under a heavy load. Steps 3 and 4 therefore use the trace and the per-file clocks: no sample with a throttle reason active, every sample with utilisation of at least 90 % at `F`, and the SM clock read before and after every locked benchmark (`clocks_before`, `clocks_after`) at `F`. The counters are still recorded. The probe at 1545 MHz fails under both versions of the test: 40 samples with the power-cap reason, busy SM clock down to 825 MHz.

**Level chosen (2026-12-06), by the steps above.** `S` = 1635 MHz (median SM clock over the 220 power-capped samples of the unlocked run), so the first `F` was 1545 MHz (`results/locked/clock-lock.txt`). Probes at 1545, 1455, 1380, 1305, 1230, 1155, 1095, 1035, 975, 915 and 855 MHz failed, with 40, 30, 26, 19, 9, 4, 4, 2, 3, 2 and 1 samples with the power-cap reason (`results/locked/probe-<F>/gpu-trace.json`). The probe at 810 MHz passed: 0 of 266 samples, every busy sample at 810 MHz, at most 67.89 W. **`F` = 810 MHz**, memory 6251 MHz. The locked `bench_all` run passed step 4: all 488 samples of its trace at 810 MHz and 6251 MHz, none with a throttle reason, at most 67.82 W and 57.72 °C (`results/locked/gpu-trace.json`; TESTING T7.7). The heaviest load explains the low level. cuBLAS at 4096³ is held by the 72 W limit at every lock from 1545 down to 915 MHz: its median call gives 46.1 to 48.5 TFLOP/s at all of them (`results/locked/probe-<F>/gemm.json`), and only its fastest calls follow the lock.

**Files.** `results/unlocked/`: unlocked re-run, same commit as the locked run (5055c0b), immediately before the lock. `results/locked/`: the locked run, the supported clocks, the lock commands with nvidia-smi's replies, and the probes in `results/locked/probe-<F>/`. Each run directory has its trace and its summary (`gpu-trace.json`). The locked run's trace is one file, `gpu-trace.csv`. The unlocked run's trace has two parts: `scripts/bench_all.sh` stopped after `bench_softmax`, whose row `f32 65536x256` reached 105.04 % of copy (T7.2; 104.98 % on 2026-12-03). The output of that row is 64 MiB (67.1 MB) against a 48 MiB L2 cache (`l2_cache_bytes`), and Nsight Compute counts 43.0 MB of DRAM writes during one call (`results/ncu/dram-softmax-f32-65536x256.csv`), so the cause is the write-back effect of section 7 for an output a little larger than the L2, not a wrong byte count. The row is not used in README. The rest of that run was started by hand with the same per-benchmark commands (`gpu-trace-1.csv` up to the stop, `gpu-trace-2.csv` after it; LOG). The run of 2026-12-03 stays in `results/*.json`.

## 7. Copy bandwidth of this L4

`bench/bench_bandwidth.cu` measures, for buffer sizes `64 MiB, 256 MiB, 1 GiB`: (a) `cudaMemcpyAsync` device-to-device, (b) a copy kernel reading and writing `float4` with a grid-stride loop, (c) a read kernel: `float4` grid-stride loads summed per thread, one partial sum written per thread. GB/s counts read + write for (a) and (b): `2·bytes / t`, and the bytes read for (c): `bytes / t`. The **copy bandwidth** used as 100 % in sections 1–3 is (b) at 1 GiB. The **read bandwidth** (c) at 1 GiB is the ceiling for the read-only reduction (T7.2): a pure read stream does not pay the read/write turnaround of the DRAM bus, and measured on this L4 it runs faster than the copy kernel, so a reduction can exceed 100 % of copy without any error in its byte count. (c) was added after the first reduction run showed this; see LOG. A second effect: when a memory-bound kernel's output is smaller than the L2 cache (`l2_cache_bytes` in the result file, 48 MB), its writes can stay in L2 as dirty lines while the timer stops, so DRAM carries fewer bytes than the byte count of sections 2 and 3 says and the kernel can exceed 100 % of copy. Such rows carry `"output_fits_l2": true`; the README table only uses shapes with larger outputs. A datasheet number is never used as the denominator; README may quote the datasheet figure only next to the measured one, labelled as such.

## 8. Profiling with Nsight Compute

For each kernel version at one shape (reduction `2^26`; softmax and LayerNorm `8192×4096` fp16 and fp32; GEMM v1–v4 and cuBLAS at `4096³`; attention naive and fused at `B=4, H=16, S=2048`, causal 0) `scripts/profile.sh` runs `ncu` with `--section SpeedOfLight --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --section Occupancy --section LaunchStats` and exports CSV with `ncu --import <rep> --csv --page raw` to `results/ncu/<kernel>-<version>.csv`. A short `results/ncu/summary.json` (written by `scripts/ncu_summary.py`) keeps per kernel: duration, achieved DRAM throughput as % of peak, SM throughput %, achieved occupancy, registers per thread, shared memory per block, and for GEMM v4 the tensor-pipe utilisation (`CHECK:` exact metric name on this ncu version, e.g. `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active`; find with `ncu --query-metrics`). The `.ncu-rep` files are not committed. If `ncu` cannot read counters (`ERR_NVGPUCTRPERM`), the builder may run it with `sudo` if that works without a password; driver settings are never changed and the machine is never rebooted; otherwise the failure is written to `results/ncu/FAILED.txt` and LOG.

## 9. Kokoro-82M inference: CPU against GPU

**What runs.** The Kokoro-82M text-to-speech model in ONNX form (files in [DATA.md](DATA.md)), fp32 model file, one voice (`af_heart`), speed 1.0, through ONNX Runtime from Python, on the GPU host only. Three providers, same ONNX Runtime package (`onnxruntime-gpu`, which also contains the CPU provider) and same model file:

| Name | Provider | Settings |
|---|---|---|
| `cpu` | `CPUExecutionProvider` | `intra_op_num_threads = 4`, `inter_op_num_threads = 1`, graph optimisation `ORT_ENABLE_ALL` |
| `cuda` | `CUDAExecutionProvider` (device 0), CPU fallback for unsupported nodes allowed and counted | same session options |
| `trt` | `TensorrtExecutionProvider` with CUDA and CPU fallback, engine cache in `models/trt-cache/` | **time box: 60 minutes of work in total.** If it does not run correctly within the box, `results/inference-trt.json` records `{"status": "not completed", "reason": …}` and the README row says so |

**Inputs.** The model input is phoneme token ids, not text. Text-to-phoneme conversion (G2P) is done **once**, outside every timed path, by `inference/g2p.py` (package `misaki[en]`, installed only for this step with `uv run --with "misaki[en]"`; `CHECK:` that it installs from PyPI on the GPU host. It may use espeak-ng through the pip package `espeakng-loader`, which is allowed; an espeak-ng from apt is not. If G2P cannot be installed from PyPI, the builder records it and stops at the G2P step of M5). The phoneme strings are committed in `inference/texts.json`, so CPU and GPU runs see identical tokens. Tokenisation maps each phoneme character to an id with the vocabulary of the model's `config.json` / `tokenizer.json`, drops characters not in the vocabulary (counted and reported), and pads with id `0` at both ends; at most 510 ids per call. The style vector is row `len(ids_without_padding)` of the voice array (`[510, 1, 256]` float32, `CHECK:` shape). Input names and dtypes of the graph are `CHECK:` (expected `input_ids` int64 `[1, L]`, `style` float32 `[1, 256]`, `speed` float32 `[1]`; output `waveform` float32, 24 000 Hz); the builder records the real ones in DATA.md.

**Text set** (`inference/texts.json`, fixed now, written for this repository):

- `short` (one sentence): "The quick test sentence checks how fast the first sound arrives."
- `medium` (three sentences): "Graphics processors run thousands of threads at once. A speech model turns a line of text into sound in a single pass. This sentence is here to make the clip a few seconds longer."
- `long` (eight sentences): "Text to speech is a common job for a small GPU. The model reads phonemes, predicts how long each one should last, and then builds a waveform from that plan. On a processor the same work runs on a handful of cores. On a graphics card it spreads across many more. Whether that is faster depends on how much of the model fits the card's strengths. Short clips may be dominated by fixed costs, such as copying data and launching work. Longer clips give the card more to do at once. This paragraph exists to measure the difference."

**Chunking.** Each text is split at sentence ends (`.`, `!`, `?` followed by a space or the end). Each sentence is one model call, run in order. The waveform of a text is the concatenation of its sentence waveforms.

**Metrics** (per provider and text):

- **Time to first audio (TTFA)**: wall time from the start of the first sentence's `session.run` (inputs already tokenised, as numpy arrays on the host) to the return of its waveform as a numpy array. Host-to-device and device-to-host copies are included.
- **Wall time**: the same, to the return of the last sentence.
- **Audio seconds** = total samples / 24 000.
- **Real-time factor (RTF)** = wall time / audio seconds (below 1 is faster than real time).
- **Audio seconds per wall-clock second** = 1 / RTF.
- **Dollars per hour of audio** = `0.8048 / (audio seconds per wall-clock second)`. `$0.8048` is the on-demand price per hour of the g6.xlarge instance (1 × L4, 4 vCPUs, 16 GB) in us-east-1, recorded on 2026-12-01; prices change. The CPU rows use the same price, because the CPU run uses the same instance's 4 vCPUs; a cheaper CPU-only instance would change the CPU figure, and README says so. Single stream, batch 1, no concurrent requests: this is a latency set-up, not a throughput-optimised one.
- **Cold start** (recorded, not in the table): session creation time and the first call's time, for each provider (it matters most for `trt`, which builds an engine).

**Protocol.** Session created once per provider. 3 untimed runs of the whole text set, then 10 timed runs; each metric is the median over the 10, with min and max beside it. `time.perf_counter()`. Runs are wrapped in `flock /tmp/gpu-timing.lock` (the CPU run too, so another agent's GPU work does not steal host CPU). The script records ONNX Runtime version, providers actually assigned (`session.get_providers()`), and how many graph nodes fell back to CPU (from ORT verbose logs, `CHECK:` how; if not obtainable, `[X]`).

**Output check (no speed-up from wrong output).** `inference/check.py` compares, per text, the `cuda` (and `trt` if it ran) waveform with the `cpu` waveform from the same tokens:

1. **Determinism first.** Two `cpu` runs are compared. If they are bitwise equal, the model is deterministic and rule A applies; if not, the model contains random operations (the vocoder's noise source can), rule B applies. The script records which, and the names of any `Random*` operators found in the graph.
2. **Rule A (deterministic).** Sample counts equal, and signal-to-error ratio `10·log10(Σ cpu² / Σ (gpu − cpu)²) ≥ 30 dB`.
3. **Rule B (random ops).** Sample counts equal, and the mean absolute difference of log-mel spectrograms (80 mel bands, 1024-point FFT, hop 256, `20·log10(max(mag, 1e-5))`) between `gpu` and `cpu` is at most `1.5 ×` the same distance between the two `cpu` runs `+ 0.1 dB`.
4. Sample counts are compared exactly because they follow from the predicted durations; if they differ, the check fails and the speed numbers for that provider are reported as **not valid** in README.

Why these numbers: 30 dB SNR means the error carries a thousandth of the signal's energy — floating-point reordering on a GPU typically gives far more (`[X]` measured), a wrong kernel or a wrong precision path far less. Rule B compares GPU-vs-CPU to the model's own run-to-run spread, so it does not pass a GPU path that is noisier than the model's own randomness. The thresholds are fixed here, before any run, and are not changed after seeing results.

Audio files are written to `inference/out/` (git-ignored) for listening; they are not committed.

### Amendment of 2026-12-02: rule C (phase-insensitive output check)

Rule A above stays on record and its results stay in `results/inference-check.json` (the `cuda` and `cuda-fp32` providers failed it: 10.7 to 12.9 dB and 22.6 to 23.0 dB against 30 dB). It is not deleted and not re-scored. What changes is which rule decides VALID or NOT VALID in the README.

**Why rule A could not separate right from wrong output for this model.** Rule A compares waveform samples. The vocoder builds its excitation from a running phase sum (`Sin` and `CumSum` in the graph), so a tiny numeric change moves the phase of the whole waveform while the spectrum and the speech stay the same. The evidence is the model against itself: the CPU provider with graph optimisation off has an SNR of 25.4, 26.1 and 26.3 dB against the reference CPU run (`results/inference-sensitivity.json`), below 30 dB, although both runs are the same network on the same tokens. A test that a correct run fails does not say whether the GPU output is right or wrong. Rule A would catch a gross error (wrong tokens, wrong precision path by orders of magnitude), but it cannot tell phase drift from damage.

**Disclosure about order.** The log-mel distances of `cuda` (0.41, 0.40, 0.41 dB) and `cuda-fp32` (0.29, 0.27, 0.25 dB) against `cpu` were already printed by `inference.check` under rule A and are in `results/inference-check.json` and `docs/INFERENCE.md`; so the author of this amendment had seen them. The rule is therefore not blind to those three numbers. What is fixed here, before any rule C number is computed on GPU audio, is the construction of the thresholds: they come only from CPU-versus-CPU comparisons, with the margin declared below, a round factor chosen as a convention (2) and not fitted to any GPU figure. The speech-to-text word error rates of the GPU audio have not been seen.

**Rule C.** For a provider and a text, all three must hold, each against the `cpu` audio (`r0`) of the same tokens:

- **(a) Log-mel distance** (`inference.check.logmel_distance`: 80 mel bands, 1024-point FFT, hop 256, `20·log10(max(mag, 1e-5))`, mean absolute difference in dB) is at most `T_mel = 2 × M`, where `M` is the largest log-mel distance between the reference `cpu` audio and any CPU variant, over all texts and variants.
- **(b) Transcripts.** Both audios are transcribed with faster-whisper (CTranslate2) model `small.en`, CPU, fp32, beam size 5, temperature 0, no voice-activity filter, no conditioning on previous text, the audio resampled from 24 kHz to 16 kHz in memory by spectrum truncation. Transcripts are lower-cased and split into words on every run of characters other than letters, digits and apostrophes. The word error rate of the provider transcript against the `cpu` transcript is at most `T_wer = W + 0.02`, where `W` is the largest word error rate of any CPU variant against the reference `cpu` transcript. The margin is 2 percentage points of words.
- **(c) Durations** (sample counts at 24 000 Hz) differ by at most 1 % of the `cpu` duration.

**CPU variants** (the yardstick, same model and tokens, only arithmetic order differs): one thread; two threads; graph optimisation off; basic graph optimisation (`cpu_1_thread`, `cpu_2_threads`, `cpu_no_graph_optimisation`, `cpu_basic_graph_optimisation`). Their audio is regenerated on the GPU host by `python -m inference.check_c cpu --out results/inference-check-c-cpu.json`, which writes `thresholds` into the same file. That file is committed together with this amendment, before the GPU step.

**Thresholds fixed (same day, before any CPU-versus-GPU number under rule C).** From `results/inference-check-c-cpu.json` (commit 1 of this amendment): the largest CPU-versus-CPU log-mel distance is `M` = 0.2103 dB (graph optimisation off, `short`), so `T_mel` = 0.4206 dB; every CPU variant transcribes to exactly the same words as the reference, so `W` = 0 and `T_wer` = 0.02; durations were equal for every variant. These values are not changed afterwards. Note that the `cuda` `long` distance seen earlier under rule A (0.41 dB) lies just under `T_mel`; that closeness was known when the factor 2 was chosen, which is why the disclosure above is there.

**Listening note (not the test).** On 2026-12-02 the owner listened to the `cpu` and `cuda` pairs for the short, medium and long texts and reports that they sound the same. This is context. It does not decide anything, and rule C is computed without it.

**What rule C does and does not show.** It shows that the GPU audio has the same spectral envelope over time, says the same words according to one speech recogniser, and has the same length, within the spread that correct CPU runs already show. It does not show waveform identity (rule A said so, and it was right about that), nor that the audio is free of artefacts a recogniser ignores. The thresholds are fixed by this amendment and are not changed after any GPU figure is computed; if rule C fails for a provider, that is the finding.

### Amendment of 2026-12-07: TensorRT, second attempt (`trt-split`)

**Why.** The `trt` row stopped inside its 60-minute box at TensorRT's engine build ("Myelin graph could not be created", [INFERENCE.md](INFERENCE.md#tensorrt-not-completed)). The owner set a second box of about two hours of work, from 05:43 UTC on 2026-12-07: find the node or subgraph that fails, then run TensorRT on the parts it can build, with the rest on ONNX Runtime's CUDA provider, or rewrite the failing pattern, with no silent fallback. A throwaway probe on the host came first (LOG); this amendment is written after it and before any TensorRT audio exists. The design, the check and the timing below are fixed here.

**Probe** (`inference/trt_probe.py`, TensorRT 10.16.1.11 called directly, not through ONNX Runtime; record `results/locked/trt-kokoro-probe.json`). It parses the whole graph and builds it with TensorRT's verbose log; builds the first n nodes of the graph, with every tensor they hand to a later node as an output, and bisects n for the smallest prefix whose build fails, once for any failure and once for the "Myelin graph could not be created" warning of the whole graph; and builds the three pieces below. Every build has one optimisation profile: `input_ids` of 65 ids (the first sentence of `short`) for the whole graph and its prefixes, the profiles below for the pieces.

**The cut.** The probe showed that the graph builds up to the duration alignment: the predicted durations are summed (`/encoder/CumSum`) and `/encoder/Range` builds the frame index 0 … F − 1, so F, the number of frames, is known only after the durations are computed (a data-dependent shape). `inference/split.py` cuts the graph there into three ONNX files (`onnx.utils.extract_model`; the cut tensors renamed):

| Piece | Inputs | Outputs |
|---|---|---|
| `encoder` | `input_ids`, `style`, `speed` | `durations` (`/encoder/Cast_output_0`, int64 `[1, L]`), `d_t` (`/encoder/Transpose_output_0`, `[1, 640, L]`), `t_en` (`/encoder/text_encoder/Transpose_2_output_0`, `[1, 512, L]`) |
| `align` | `durations`, `d_t`, `t_en` | `en` (`/encoder/MatMul_output_0`, `[1, 640, F]`), `asr` (`/encoder/MatMul_1_output_0`, `[1, 512, F]`) |
| `decoder` | `en`, `asr`, `style` | `waveform` |

The cut changes no arithmetic: the three pieces run in sequence compute the same operations as the whole graph (TESTING T8.8). In `decoder`, F is an input dimension, so its shapes follow from its inputs.

**The `trt-split` provider.** One ONNX Runtime session per piece, with `TensorrtExecutionProvider` as its only provider and the session option `session.disable_cpu_ep_fallback` set to 1: if TensorRT does not take every node of a piece, session creation fails, and that failure is the result. No node runs on the CUDA or CPU provider, so nothing can fall back to them; `disable_fallback()` and the provider check of `inference/run.py` stay on for every session. Provider options, the same for the three pieces apart from the profiles: `device_id` 0, `trt_engine_cache_enable` with the cache in `models/trt-cache-split/`, `trt_op_types_to_exclude` empty (ONNX Runtime's default list excludes `NonZero`, which `decoder` has), and explicit profiles (min, opt, max), so that each engine is built once: `input_ids` 3, 64 and 512 ids; `durations`, `d_t` and `t_en` with L = 3, 64 and 512; `en` and `asr` with F = 1, 128 and 2048. Everything else stays at the provider's defaults: an fp32 network, no fp16, and TensorRT's default of allowing TF32, as ONNX Runtime's CUDA provider does. One model call of this section is the three sessions run in sequence; the tensors between them pass through host memory as numpy arrays inside the timed call, as the input and output copies do.

**Check.** Rule C with its thresholds unchanged (log-mel distance 0.4206 dB, word error rate 0.02, durations within 1 %), against the `cpu` audio of the run of 2026-12-03 (`inference/out/cpu-*-r0.npy`), by `python -m inference.check_c gpu --runs results/locked --out results/locked/inference-check-c.json`, before any number of `trt-split` is compared with another. If it fails, the measured values are the result and its times are not a comparison.

**Timing.** The protocol of this section (session once, 3 untimed passes, 10 timed passes, medians) under `flock`, with the GPU clocks locked as in section 6 (810 MHz, 6251 MHz) and `scripts/gpu_trace.sh` around the runs. `cpu` and `cuda` are timed again the same way, just before `trt-split`, so that the three rows share the lock and the day; the files of 2026-12-02/03 stay as they are. Files: `results/locked/inference-{cpu,cuda,trt-split}.json`, the trace `results/locked/gpu-trace-inference.csv` and its summary `.json`.

**Stop line.** About two hours of work from 05:43 UTC. What has run or failed by then is recorded as it is; the GPU clocks are reset at the end (PLAN M7).

**Addendum, same day, after `trt-split` failed rule C: `trt-split-fp32`.** `trt-split` fails rule C on all three texts (`results/locked/inference-check-c.json`); that result stands whatever follows. To see whether TF32 explains it, as `cuda-fp32` was added for `cuda` on 2026-12-02, one more provider is fixed here before it runs: `trt-split-fp32`, the same three pieces, sessions, options and profiles, in a process with the environment variable `NVIDIA_TF32_OVERRIDE=0`, which TensorRT's developer guide says disables TF32 when an engine is built, despite the builder flag; its engines get their own cache, `models/trt-cache-split-fp32/`. Same check (same command, which now finds it), same timing, file `results/locked/inference-trt-split-fp32.json`, timed in a second traced run after the first (`results/locked/gpu-trace-inference-2.csv` and `.json`). The order is disclosed: this variant was written after the log-mel distances of `trt-split` were seen.

**Second addendum, same day: `trt-split-sin`.** `trt-split-fp32` fails rule C as `trt-split` does, and the piece-by-piece diagnosis (`inference/split_mix.py`, `results/locked/trt-split-mix.json`) puts the change in TensorRT's `decoder` engine. One suspect there, not yet tested: the harmonic source computes `Sin` (`/decoder/decoder/generator/m_source/l_sin_gen/Sin`) of a running phase that reaches large values, and a fast sine approximation loses accuracy on large arguments. `trt-split-sin` is `trt-split` with one graph rewrite in `decoder`, written before it runs: the argument x of that node is reduced to r = (x − k·C1) − k·C2 with k = round(x / 2π), C1 = 6.28125 (exact in fp32) and C2 = 2π − C1, and the node takes `Sin(r)`; sin(r) = sin(x) in exact arithmetic, and in fp32 the two differ by less than 1e-5 for |x| < 2^17 (TESTING T8.10). Its pieces go to `models/kokoro-split-sin/`, its engines to `models/trt-cache-split-sin/`; TF32 at TensorRT's default, as `trt-split`. Same check and timing, file `results/locked/inference-trt-split-sin.json`, trace `results/locked/gpu-trace-inference-3.csv` and `.json`. This variant too was written after the results above were seen; if it passes, it is a TensorRT run of a rewritten graph, and README says so.

## 10. Results files and the commands that write them

Every result file is JSON with a `meta` object: `command` (the exact command line), `git` (short commit of the Mac repository that was copied to the host, passed in by the script), `date` (UTC, ISO 8601), `gpu`, `driver`, `cuda` (nvcc version), `clocks_before`, `clocks_after` (section 6), since 2026-12-06 `clock_events_before`, `clock_events_after` (section 6), and `rows`. The commit is taken from the environment variable `CK_GIT` (the GPU host copy has no `.git`; `scripts/bench_all.sh` is started as `CK_GIT=$(git rev-parse --short HEAD)` from the Mac side). Each kernel row has the keys `kernel` (`copy_kernel`, `memcpy`, `reduce_sum`, `softmax`, `layernorm`, `gemm`, `attention`, and `block` for section 15), `version` (`v1_naive`, `v2_smem_tiled`, `v3_reg_blocked`, `v4_tensor_core`, `cublas`, `naive`, `fused`, `torch_sdpa`, and for the softmax files of section 14 `split_rows`, `one_block`, `torch_softmax`; for section 15 `trt`, `torch_eager`, `ck_fused`, `ck_v4`, `torch_mm_f32`, `torch_linear`, `ck_layernorm`, `torch_layer_norm`; absent for single-version kernels), `part` (section 15 only: `block`, `attention`, `qkv`, `proj`, `fc1`, `fc2`, `ln1`), `dtype` (`f32`, `f16`, `f16f32`), `shape` (a string: `n` for the reduction, `rowsxcols`, `MxNxK`, `BxHxSxD`, or `64MiB`/`256MiB`/`1GiB`), `causal` (attention only, 0 or 1), `median_ms`, `p10_ms`, `p25_ms`, `p75_ms`, `p90_ms` (`p25_ms` and `p75_ms` since 2026-12-06), `iters`, `l2_flushed`, `checked` (TESTING T7.3), and the derived `gbps`, `pct_copy`, `tflops`, `pct_cublas` that apply. Each inference file has `status` (`ok` or `not completed`), `providers_used`, `ort_version`, `cold_start`, and one row per text with `text`, `sentences`, `tokens_sha256`, `ttfa_ms`, `wall_s`, `audio_s`, `rtf`, `audio_s_per_s`, `usd_per_audio_hour` (medians) and their min and max. `results/inference-check.json` has `rule` (`A` or `B`), `random_ops`, and `providers: {name: {valid, per_text: [...]}}`.

| File | Written by | Section |
|---|---|---|
| `results/env.json` | `scripts/env.sh > results/env.json` | GPU, driver, CUDA, CPU model, `l2CacheSize`, ORT and torch versions |
| `results/bandwidth.json` | `flock /tmp/gpu-timing.lock build/bench/bench_bandwidth --out results/bandwidth.json` | 7 |
| `results/reduction.json` | `flock … build/bench/bench_reduction --out results/reduction.json` | 1 |
| `results/softmax.json` | `flock … build/bench/bench_softmax --out results/softmax.json` | 2 |
| `results/layernorm.json` | `flock … build/bench/bench_layernorm --out results/layernorm.json` | 3 |
| `results/gemm.json` | `flock … build/bench/bench_gemm --out results/gemm.json` | 4 |
| `results/attention.json` | `flock … build/bench/bench_attention --out results/attention.json` | 5 |
| `results/attention-torch.json` | `flock … uv run python bench/attention_torch.py --out results/attention-torch.json` | 5 |
| `results/unlocked/*.json`, `results/unlocked/gpu-trace-1.csv`, `-2.csv` | `CK_GIT=<commit> scripts/gpu_trace.sh results/unlocked/gpu-trace-1.csv scripts/bench_all.sh results/unlocked` (clocks not locked); after its T7.2 stop, the remaining benchmarks with their SPEC 10 commands under `scripts/gpu_trace.sh results/unlocked/gpu-trace-2.csv` (LOG) | 6, amendment of 2026-12-06 |
| `results/locked/*.json`, `results/locked/gpu-trace.csv` | the same command with `locked` in place of `unlocked`, after the lock of section 6 | 6, amendment |
| `results/unlocked/gpu-trace.json`, `results/locked/gpu-trace.json`, `results/locked/probe-<F>/gpu-trace.json` | `python3 scripts/gpu_trace.py summary <dir>/gpu-trace*.csv --out <dir>/gpu-trace.json` (the parts of a run in order) | 6, amendment |
| `results/locked/supported-clocks.txt` | `nvidia-smi -q -d SUPPORTED_CLOCKS > results/locked/supported-clocks.txt` | 6, amendment |
| `results/locked/clock-lock.txt` | the lock commands of section 6, the choice of `F` (`scripts/gpu_trace.py choose`) and nvidia-smi's replies | 6, amendment |
| `results/locked/probe-<F>/` | `scripts/gpu_trace.sh results/locked/probe-<F>/gpu-trace.csv` around `bench_gemm` and `bench/attention_torch.py`, each with `--out` in that folder | 6, amendment |
| `results/tests-cuda.txt` | `ctest --test-dir build --output-on-failure 2>&1 \| sed "s\|$PWD\|<repo>\|g" \| tail -n 40 > results/tests-cuda.txt` | TESTING |
| `results/tests-python.txt` | `uv run pytest -q 2>&1 \| sed "s\|$PWD\|<repo>\|g" \| tail -n 40 > results/tests-python.txt` | TESTING |
| `results/sanitizer.txt` | `scripts/sanitize.sh > results/sanitizer.txt` | TESTING 6 |
| `results/ncu/<kernel>-<version>.csv`, `results/ncu/summary.json` | `flock … scripts/profile.sh` | 8 |
| `results/locked/softmax-long.json` | `flock /tmp/gpu-timing.lock build/bench/bench_softmax_long --out results/locked/softmax-long.json`, clocks locked (section 6) | 14 |
| `results/locked/softmax-long-torch.json` | `flock /tmp/gpu-timing.lock uv run --group gpu python bench/softmax_long_torch.py --out results/locked/softmax-long-torch.json`, clocks locked | 14 |
| `results/locked/gpu-trace-softmax-long.csv`, `.json` | `scripts/gpu_trace.sh results/locked/gpu-trace-softmax-long.csv` around the two commands above; summary by `scripts/gpu_trace.py summary` | 14 |
| `results/ncu/dram-softmax-long-<dtype>-64x1048576.csv` | `flock … sudo -n ncu --nvtx --nvtx-include "ck_profile/" --cache-control none --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum -o <rep> build/bench/profile_kernel softmax-long-<dtype> 64 1048576`, then `ncu --import <rep> --csv --page raw` | 14 |
| `results/ncu/torch-softmax-launch.csv` | `flock … sudo -n ncu --clock-control none --cache-control none --kernel-name regex:SoftMax --metrics launch__grid_size,launch__block_size -o <rep> .venv/bin/python <script>` on one `torch.softmax` call per benchmark shape and dtype (LOG has the script), then `ncu --import <rep> --csv --page raw` | 14 |
| `results/ncu/dram-softmax-long.json` | `python3 scripts/ncu_dram.py results/ncu/dram-softmax-long-f32-64x1048576.csv results/ncu/dram-softmax-long-f16-64x1048576.csv --out results/ncu/dram-softmax-long.json` | 14 |
| `results/locked/trt-block-build.json`, engines and ONNX files in `models/trt-block/` (not committed) | `flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py build --out results/locked/trt-block-build.json`, clocks locked | 15 |
| `results/locked/trt-block.json` | `flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py run --out results/locked/trt-block.json`, clocks locked | 15 |
| `results/locked/gpu-trace-trt-block.csv`, `.json` | `scripts/gpu_trace.sh results/locked/gpu-trace-trt-block.csv` around the `run` command; summary by `scripts/gpu_trace.py summary` | 15 |
| `results/inference-cpu.json` | `flock … uv run python -m inference.run --provider cpu --out results/inference-cpu.json` | 9 |
| `results/inference-cuda.json` | `flock … uv run python -m inference.run --provider cuda --out results/inference-cuda.json` | 9 |
| `results/inference-trt.json` | `flock … uv run python -m inference.run --provider trt --out results/inference-trt.json` | 9 |
| `results/inference-check.json` | `uv run python -m inference.check --out results/inference-check.json` | 9 |
| `results/inference-check-c-cpu.json` | `uv run --group inference --group asr python -m inference.check_c cpu --out results/inference-check-c-cpu.json` | 9 (rule C) |
| `results/inference-check-c.json` | `uv run --group inference --group asr python -m inference.check_c gpu --out results/inference-check-c.json` | 9 (rule C) |
| `results/inference-recheck.json` | see `docs/INFERENCE.md` (re-timing of 2026-12-02, written beside the committed runs) | 9 |
| `results/locked/trt-kokoro-probe.json` | `flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.trt_probe all --out results/locked/trt-kokoro-probe.json`, clocks locked | 9 (amendment of 2026-12-07) |
| `results/locked/inference-<name>.json` for `cpu`, `cuda`, `trt-split`, `trt-split-fp32`, `trt-split-sin` | `flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.run --provider <name> --out results/locked/inference-<name>.json`, clocks locked, the TensorRT libraries on `LD_LIBRARY_PATH` (INFERENCE.md) | 9 (amendment of 2026-12-07) |
| `results/locked/gpu-trace-inference.csv`, `-2.csv`, `-3.csv` and their `.json` | `scripts/gpu_trace.sh` around those runs (the first three providers, then `trt-split-fp32`, then `trt-split-sin`); summary by `scripts/gpu_trace.py summary` | 9 (amendment of 2026-12-07) |
| `results/locked/inference-check-c.json` | `UV_PROJECT_ENVIRONMENT=.venv-asr uv run --group inference --group asr python -m inference.check_c gpu --runs results/locked --out results/locked/inference-check-c.json` (thresholds from `results/inference-check-c-cpu.json`) | 9 (rule C, amendment of 2026-12-07) |
| `results/locked/trt-split-mix.json` | `flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.split_mix --out results/locked/trt-split-mix.json` | 9 (amendment of 2026-12-07) |
| `results/locked/trt-split-decoder-values.json` | `flock /tmp/gpu-timing.lock uv run --group inference --group trt python -m inference.split_values --out results/locked/trt-split-decoder-values.json` | 9 (amendment of 2026-12-07) |
| `results/locked/nsys-trt-split-kernels.csv`, `nsys-trt-split-fp32-kernels.csv` | `nsys profile --trace=cuda` around three calls of one sentence (LOG has the script), then `nsys stats --report cuda_gpu_kern_sum --format csv` | 9 (amendment of 2026-12-07) |
| README results table | `uv run --no-project --python 3.13 scripts/results.py --write README.md` | 11 |

`scripts/bench_all.sh DIR` runs the benchmark rows in this order on the GPU host (since 2026-12-07 followed by the two section 14 benchmarks) and writes them, with `env.json`, into `DIR` (`results/unlocked` or `results/locked` since 2026-12-06; the run of 2026-12-03 wrote `results/`). Results are copied back to the Mac with rsync and committed on the Mac.

## 11. README numbers

README holds one results table between the lines `<!-- results:begin -->` and `<!-- results:end -->`. It is generated by `scripts/results.py` from `results/*.json`; a value whose file or row is missing is `[X]`. Since 2026-12-06 each kernel row has two groups of columns, clocks locked (`results/locked/`) and clocks unlocked (`results/unlocked/`), each with the value, the relative figure and the spread of section 6 (`[X]` for a row without quartiles); a kernel value is never taken from another directory, so the run of 2026-12-03 in `results/*.json` does not fill a missing cell. The inference rows are read from `results/` as before. Since 2026-12-07 a third table holds the transformer block of section 15 and its parts (`results/locked/trt-block.json`, locked clocks only): median in ms, TFLOP/s, `pct_torch` and the spread. Since the same day a fourth table holds the Kokoro runs of section 9 with the clocks locked (amendment of 2026-12-07: `results/locked/inference-{cpu,cuda,trt-split}.json`, labels from `results/locked/inference-check-c.json`); a GPU row there shows its numbers only if rule C passes in that file. Nobody edits it by hand. `scripts/results.py --check README.md` exits non-zero if the table in README differs from what the files produce; CI runs it. Any number elsewhere in README or `docs/` must be in a results file and cite it.

## 12. Build

CMake ≥ 3.24, languages CXX and CUDA, `CMAKE_CUDA_ARCHITECTURES 89`, C++17 / CUDA 17, `-lineinfo` (for ncu source view). Warnings are errors: host `-Wall -Wextra -Werror`, device `--Werror all-warnings`. Targets: `ck` (static), `ck_shared` (`libck.so`), `bench_bandwidth`, `bench_reduction`, `bench_softmax`, `bench_layernorm`, `bench_gemm`, `bench_attention`, `bench_softmax_long` (section 14), and one test executable per family `test_<family>` registered with CTest. Tests that need a GPU and find none exit with code 77, which CTest reports as skipped. CI (no GPU) only compiles (section 13).

## 13. Continuous integration

`.github/workflows/ci.yml`: (a) `python` job on ubuntu-latest: `uv sync --group dev`, `ruff check`, `ruff format --check`, `pytest -m "not gpu"`, `scripts/results.py --check README.md`. (b) `cuda-build` job in the container `nvidia/cuda:13.0.0-devel-ubuntu24.04` (`CHECK:` that the tag exists; use the closest 13.x devel tag for Ubuntu 24.04 otherwise): install cmake and ninja with apt, configure, build every target. CI has no GPU: no kernel runs there, and README says so.

## 14. Long-row softmax: a row split across blocks (fp32 and fp16)

Added on 2026-12-07. Section 2's kernel gives each row to one block of at most 256 threads, which reads the row three times. At `2048×32768` fp32 it reaches 59.46 % of copy with locked clocks (`results/locked/softmax.json`); rows longer than 65 536 columns are outside its limits; and a matrix of a few long rows leaves most SMs without work. This section adds a version for long rows. Section 2 and its kernel do not change.

**Definition.** The softmax of section 2: the same formula, the same fp16 rule (fp16 input and output, all arithmetic in fp32, one rounding at the end) and the same `-inf` rule (each row keeps a finite entry; a masked entry gives exactly `0`). Functions:

- `size_t ck_softmax_long_workspace_bytes(int rows, int cols)`: the workspace the call needs, enough for either dtype; `0` outside the limits.
- `ck_softmax_long_f32(const float* x, float* y, int rows, int cols, void* workspace, size_t workspace_bytes, void* stream)`
- `ck_softmax_long_f16(const void* x, void* y, int rows, int cols, void* workspace, size_t workspace_bytes, void* stream)`

Limits: `1 ≤ rows ≤ 2^20`, `1 ≤ cols ≤ 2^24` (16 777 216). `x` and `y` may not alias. A null workspace, or `workspace_bytes` below the returned size, is `CK_ERR_INVALID`. The result is deterministic: the same input gives the same bits on every call (no floating-point atomics).

**Method.**

1. *Chunks.* A row is cut into chunks of `kChunk = 4096` columns; the last chunk of a row may be shorter. One block of 256 threads owns one chunk, and thread `t` keeps the chunk's columns `t, t + 256, …, t + 15·256` in registers, so the 32 lanes of a warp read 32 consecutive elements per load.
2. *Pass 1* (`stats` kernel). From one read of its chunk, a block computes the chunk's maximum `m_k`, then `s_k = Σ exp(x − m_k)` over the chunk, both from the registers, and writes the pair to the workspace. A chunk of only `-inf` has `m_k = -inf` and `s_k = 0`.
3. *Pass 2* (`write` kernel). Every block of a row reads all of the row's pairs and computes `M = max_k m_k`, then `S = Σ_k s_k · exp(m_k − M)`. This is the rule by which online softmax merges partial maxima and sums (Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018); here each chunk sum is rescaled exactly once. The order of the operations is fixed, so all blocks of a row get the same `M` and `S`, bit for bit. The block then reads its chunk again and writes `exp(x − M) / S`. The stream order of the two kernels is the only synchronisation between blocks.
4. *Row groups.* Rows are processed in groups of whole rows holding at most `kGroupBytes = 12 MiB` of input, a quarter of the 48 MiB L2: pass 1 and pass 2 of one group, then the next group. When pass 2 runs, its group's input has just been read by pass 1 and should still be in the L2, so DRAM carries about one read and one write per element, as for the copy kernel. A row of more than 12 MiB is a group by itself, and its second read comes partly from DRAM. The workspace holds the pairs of one group (8 bytes per chunk), and each group reuses it.

Why the maximum and the sum come from one read: computing them in two passes over the row, as section 2 does, reads `x` three times in all; taking both from one read of each chunk and merging the chunks' pairs reads it twice, and the row groups make the second read an L2 read. No partial sum can overflow (every exponent is at most 0), and inside a chunk nothing is rescaled, because the chunk is still in registers when its maximum is known. If the L2 does not keep a group's input, the kernel moves two reads and one write per element, which caps it at `2 / (1/B_read + 2/B_copy)` with the read and copy kernels of section 7: 68.8 % of copy with the locked values of `results/locked/bandwidth.json` (251.276 and 228.324 GB/s at 1 GiB).

Considered and not used: holding a row in the registers of all its blocks and synchronising those blocks inside one kernel would read `x` once without relying on the L2, but only if every block of a row is resident at the same time (otherwise the waiting blocks deadlock), which bounds the row length by the register files of the 58 SMs and needs a fallback beyond that. Thread block clusters with distributed shared memory need `sm_90`.

**Test shapes** (`rows × cols`): `1×1, 1×7, 3×1000, 2×4095, 2×4096, 2×4097, 3×12289, 4096×128, 2×32768, 1×65537, 5×100003, 7×1048577, 1×4194305`. They include sizes that are not multiples of 4096, the chunk boundary, rows of many chunks with a short last one, several row groups (`7×1048577`: groups of 2 rows in fp32 and 5 rows in fp16), a row larger than a group (`1×4194305`) and many short rows. The limit `cols = 2^24` is tested with the `constant` input.

**Inputs** (generated in the final dtype; the key sees the same values):

- `normal`: N(0, 1).
- `large`: as section 2 (fp32: `+1e4` on one random column per row; fp16: N(0,1)·8e3 clipped to ±6e4).
- `offset`: every value of a row far from 0. fp32: N(0,1) + 1e4 on even rows, N(0,1) − 1e4 on odd rows; fp16: N(0,1)·1e3 + 3e4 and N(0,1)·1e3 − 3e4. Without the maximum subtraction the even rows give `inf / inf` and the odd rows `0 / 0`.
- `masked`: each entry `-inf` with probability 1/2; in rows of at least three chunks, every entry of the first and of the last chunk as well (chunks with `m_k = -inf`); never a whole row.
- `constant`: every entry 0.5. Every `exp` is then exactly 1 and every partial sum an integer of at most `2^24`, exact in fp32, so for `cols = 2^k` every output is exactly `2^-k`, in fp32 and in fp16 (`2^-24` is the smallest fp16 subnormal). Shapes `2×4096` and `1×16777216`.

**Answer key.** As section 2: an fp64 host loop in the CUDA tests and `torch.softmax(x.double(), dim=-1)` in Python, from the same inputs.

**Tolerance and why.** Section 2's `atol` does not work for long rows: the outputs of a row average `1/cols`, so `atol = 1e-6` (fp32) or `1e-4` (fp16) accepts nearly any output of a row of a million columns. Here:

- fp32: `atol = 1e-30`, `rtol = 1e-5`. The additions that build `S` are at most 23 deep in each pass (up to 16 in one thread's loop over its elements or its pairs, then 5 + 3 levels of warp and block tree), 46 in all. A term `exp(x − M)` reaches `S` through two `expf` (2 ulp each, at most `4·u32` relative), one product (`u32`) and the subtractions `x − m_k` and `m_k − M`, whose errors add up to at most `(M − x)·u32` because `x ≤ m_k ≤ M`. Weighted by each term's share of `S`, `M − x` averages at most `ln(cols) ≤ 16.7` (the weighted average equals the entropy of the shares minus `ln S`, and `S ≥ 1`). So `S` is within `(46 + 9 + 16.7)·u32 ≈ 4.3e-6` relative, and an output adds `(5 + M − x)·u32` for its own `expf` and the division, which keeps it below `1e-5` for `M − x ≤ 90`. An output further from the maximum is below `e^-90 < 1e-30`.
- fp16: `atol = 2^-24`, `rtol = 2e-3`. The fp32 value before rounding is within `1e-5` relative (above); rounding to fp16 adds at most `u16 = 2^-11` relative for outputs of at least `2^-14` and at most `2^-25` (half the subnormal spacing) below. `rtol` leaves a factor 4 over `u16 + 1e-5`, `atol` a factor 2 over `2^-25`.
- Row sums: fp32 within `1e-5` of 1 (the error of `S` plus the weighted error of the numerators, at most `(71.7 + 4 + 16.7 + 1)·u32 ≈ 5.6e-6` by the same count); fp16 within `2^-11 + cols·2^-25 + 1e-5` (the rounding of each output: relative above `2^-14`, absolute below). Masked entries exactly `0`.

**Benchmark shapes.** `2048×32768`, `256×262144`, `64×1048576`, `16×4194304`, both dtypes, `normal`. Each has `2^26` elements, so input and output (256 MiB in fp32, 128 MiB in fp16) are larger than the L2 and no row is `output_fits_l2`. Bytes moved and metrics as in section 2: `2·rows·cols·sizeof(dtype)`, GB/s and % of copy (section 6). Rows of this kernel have `version: "split_rows"`. The same run times section 2's kernel at `2048×32768` (`version: "one_block"`), the only shape within its limits. PyTorch: `torch.softmax(x, dim=-1)` at the same shapes and dtypes (fp16 in and out; PyTorch accumulates in fp32), `version: "torch_softmax"`, timed by `bench/softmax_long_torch.py` as section 6 says (10 warm-up and 50 timed calls, one CUDA event pair per call, percentiles by the rule of `stats_of` including the median, and a 128 MiB buffer written before every timed call outside the event pair, here with `zero_()`); its output is checked once against the fp64 key with the tolerances above, and the names of the CUDA kernels it launches are recorded. Clocks are locked as in section 6. The DRAM bytes of one call at `64×1048576`, both dtypes, are counted with Nsight Compute (`dram__bytes_read.sum` and `dram__bytes_write.sum` per launch, `--cache-control none` so the L2 is not flushed between the kernels of a call, `--clock-control none` so the lock stays), to see whether pass 2 reads from the L2.

**Stop line.** This step is done when T12.1 to T12.9 pass on the L4, the sanitizer runs of TESTING 6 are clean, the planted bugs of TESTING 11 for this section are caught, and the benchmark rows are written under the locked clock next to PyTorch's. The constants above (`kChunk`, 256 threads, 16 elements per thread, `kGroupBytes`) are fixed here, before any timing, and the kernel is timed once with them (section 6: no tuning after the fact). A result below the copy bandwidth, or below PyTorch at some shape, is reported as the result; no second design is started in this step. If the checks do not pass within this working session, PLAN records the kernel as not completed and no number of it is published.

## 15. Transformer block: TensorRT, PyTorch and this repository's kernels

Added on 2026-12-07. Section 9's TensorRT attempt went through ONNX Runtime on a speech model and stopped in TensorRT's builder ([INFERENCE.md](INFERENCE.md#tensorrt-not-completed)). This section runs TensorRT directly, on a transformer block made of the operations of sections 2 to 5 at the shapes their benchmarks use, and times it next to PyTorch and next to this repository's kernels for the parts they implement. Script: `bench/trt_block.py`.

**The block.** One pre-LayerNorm transformer block, fp16 weights and activations, written as a PyTorch function (`block_forward`):

```
h  = LayerNorm1(x)                                   x: [B, S, d]
q, k, v = h · W_qkvᵀ, split into H heads of D        [B, H, S, D] each
a  = softmax(q · kᵀ / sqrt(D)) · v                   F.scaled_dot_product_attention, no mask
x1 = x + (a, heads merged) · W_oᵀ
y  = x1 + GELU(LayerNorm2(x1) · W_1ᵀ) · W_2ᵀ          y: [B, S, d]
```

B = 4, S = 2048, H = 16, D = 64, so d = 1024 and T = B·S = 8192 tokens; the MLP width is f = 8192. The attention is section 5's benchmark shape of the README row (causal 0), and the first MLP GEMM is section 4's `8192×8192×1024` (M = T, N = f, K = d); f = 8192, twice the usual 4·d, was chosen for that reason. The other GEMMs are `8192×3072×1024` (W_qkv), `8192×1024×1024` (W_o) and `8192×1024×8192` (W_2). The linear layers have no bias. LayerNorm as section 3 (eps = 1e-5, with γ and β); GELU is the exact form x·Φ(x) (`F.gelu`, with erf). No dropout and no mask (a causal block is not done: PLAN).

FLOPs per call: the GEMMs 2·T·(3d·d + d·d + f·d + d·f) = 343 597 383 680, the attention 4·B·H·S²·D = 68 719 476 736 (section 5's convention), together 412 316 860 416. LayerNorm, softmax, GELU and the adds are not counted. TFLOP/s = FLOPs / median time.

**Weights and input.** Drawn in fp32 from `torch.Generator().manual_seed(seed)` on the CPU, in the order x, γ1, β1, W_qkv, W_o, γ2, β2, W_1, W_2 (`make_weights`), then rounded once to fp16. x ~ N(0, 1); γ ~ N(1, 0.1²), β ~ N(0, 0.1²) (section 3's `normal`); a weight W, of PyTorch's shape [out, in], ~ N(0, 1/in), except the query and key rows of W_qkv, ~ N(0, 2/in). With LayerNorm outputs of variance about 1, a weight of variance 1/in keeps the variance at about 1, so each part adds a term of order 1 to y and an error in any part shows in y. The query and key gain gives the scores q·k/8 a standard deviation of about 2, so that a query spreads its weight over a few tens of keys: with variance 1/in the scores would have a standard deviation of 1, the softmax over 2048 keys would be nearly flat, and an attention output close to the mean of v would hide an attention error. The benchmark draws the weights and x with seed 1700. The engine holds the weights, so the tests use the benchmark's weights and draw their own inputs (TESTING 13).

**Two implementations of the block**, in one Python process, on the same fp16 weights and input:

| `version` | One timed call |
|---|---|
| `trt` | one `IExecutionContext.execute_async_v3` of the block engine; the input and output device buffers are bound once, before timing |
| `torch_eager` | `block_forward` under `torch.inference_mode()`: `F.layer_norm`, `F.linear` (cuBLAS), `F.scaled_dot_product_attention` (PyTorch picks the backend), `F.gelu` and two adds, each launched by PyTorch |

Every call of every row of this section runs on one CUDA stream created for the run, not on the default stream: TensorRT adds `cudaStreamSynchronize` calls to an `enqueueV3` on the default stream (its own warning, seen in a feasibility run on the host).

**The TensorRT engines.** The fp16 block goes through `torch.onnx.export` (torch 2.11's default exporter, `dynamo=True`, opset 18, weights inside the file) and TensorRT's ONNX parser into a strongly typed network (`NetworkDefinitionCreationFlag.STRONGLY_TYPED`): every tensor keeps the type the ONNX graph gives it, so TensorRT does not choose precisions, and no precision flag is set. TensorRT has no setting for the accumulation type of an fp16 matrix product (none among the builder flags or on `IMatrixMultiplyLayer` in 10.16), so its kernels may accumulate in fp16; their names say which (`f16f16_f16f32_f32` for fp32 accumulation, `f16f16_f16f16_f16` for fp16, as in cuBLAS's names), and the check below sees the effect. The builder runs with its defaults (optimisation level 3, no timing cache), plus `ProfilingVerbosity.DETAILED` so that the engine inspector can list the layers. A second engine holds the attention alone: the `F.scaled_dot_product_attention` call of the block, inputs q, k, v, output o, no weights, exported and built the same way. TensorRT 10.16.1.11 for CUDA 13: wheels `tensorrt-cu13-libs` from NVIDIA's package index and `tensorrt-cu13-bindings` from PyPI (module `tensorrt_bindings`), dependency group `trt`; the libs wheel has the SHA-256 of the one installed for section 9 (`91142c8a…`). Its libraries link the CUDA runtime statically, so it runs in the same process as PyTorch's CUDA 12.8 runtime, on PyTorch's buffers and stream. TensorRT runs directly, not through ONNX Runtime, and this path has no fallback: a node the parser rejects, a build that returns no engine, or an engine whose inputs and outputs are not the fp16 tensors above is an error, and the error is the result. The engines are built on the GPU host under the timing lock with the clocks locked (the builder times candidate kernels), once, and then timed.

**Parts.** Each part is timed on the block's own tensors: what it receives inside the block, computed once by `block_forward` in fp16 from the benchmark input.

| Part (`part`) | Shape | `version` |
|---|---|---|
| attention (section 5), `attention` | q, k, v `[4, 16, 2048, 64]` fp16, contiguous; o fp16 | `ck_fused` (`ck_attention_fused_f16`), `torch_sdpa` (`F.scaled_dot_product_attention`), `trt` (the attention engine) |
| GEMM (section 4), `qkv`, `proj`, `fc1`, `fc2` | `8192×3072×1024`, `8192×1024×1024`, `8192×8192×1024`, `8192×1024×8192`; A is the block's activation, B = Wᵀ stored as `[K, N]` | `ck_v4` (`ck_gemm_f16f32` version 4, fp32 output), `torch_mm_f32` (`torch.mm(A, B, out_dtype=torch.float32)`: cuBLAS, fp16 inputs, fp32 output), `torch_linear` (`F.linear(A, W)` as in the block: fp16 output, W read as `[N, K]`) |
| LayerNorm (section 3), `ln1` | x `[8192, 1024]` fp16, γ1, β1 | `ck_layernorm` (`ck_layernorm_f16`), `torch_layer_norm` (`F.layer_norm`) |

Like for like: within a part, every version gets the same input tensors with the same types and layout, except `torch_linear`, which reads W as the block does. `ck_v4` and `torch_mm_f32` write fp32, twice the bytes of `torch_linear`'s fp16 output, so the reference of a GEMM is `torch_mm_f32`. The block rows and the part rows are separate measurements: inside the block TensorRT may fuse a GEMM with the GELU or an add, so part times do not add up to a block time. This repository has no kernel for the GELU, the adds, the head transposes or an fp32-to-fp16 conversion, so a whole block of its kernels is not timed.

**Answer key and checks.** The key is the block, or the part, in fp64 on the GPU: the same weights and input upcast to `torch.float64`, the same `block_forward`, one sequence at a time. `block_forward` is itself checked against a loop implementation on a small configuration (TESTING T13.4), so that a mistake in its definition cannot pass through both the key and the engine.

1. *Block.* For `trt`, with `torch_eager` as the control, in the same process: no inf or NaN, `max|y_trt − y64| ≤ 2·max|y_torch − y64|` and `rms(y_trt − y64) ≤ 2·rms(y_torch − y64)`. This is the rule of FlashAttention's tests (flash-attention, `tests/test_flash_attn.py`): an fp16 implementation may be at most twice as far from the exact answer as PyTorch's own fp16 computation. The control must hold `max|y_torch − y64| ≤ 2^-5` and `rms(y_torch − y64) ≤ 2^-9`; if it does not, the key or the harness is wrong, and the check fails as a control failure.
   Why these bounds. A rigorous elementwise bound through two LayerNorms, four GEMMs with K up to 8192 and a softmax over 2048 keys is too loose to catch anything, so the bounds rest on an estimate with margins. Every tensor stored in fp16 between operations (h, q, k, v, the attention output, x1, the second LayerNorm's output, the first MLP GEMM's output, the GELU output, y) carries a rounding error with an RMS of about `u16/√3 ≈ 2.8e-4` of its own RMS. With unit-variance inputs and weights of variance 1/in, a GEMM passes an input error on at its own size, a LayerNorm divides it by the row's standard deviation (about 1), and the attention passes a score error on at about `√(Σ p²) ≈ 0.16` of its size (a few tens of keys). Added in quadrature, this gives an RMS error of about 5e-4 at y, whose RMS is about 1.2, and a largest error over the 8.4 million outputs of about 4e-3 (5.5 standard deviations, plus the final rounding of at most 2^-9 for |y| < 8). The control bounds are about 8 times (2^-5) and 4 times (2^-9) these estimates: they catch a wrong key, wrong weights or a harness that reads the output too early, whose errors are of order 0.1 to 1. The factor 2 separates rounding from a precision fault: fp16 accumulation in the 8192-long dot products of W_2 adds an RMS error of about 3e-3 (512 tensor-core steps of 16, the partial sum rounded at each) and LayerNorm variances accumulated in fp16 about 3e-3, each several times the estimate.
2. *Parts.* Each version's output is checked once against its fp64 key from the same inputs, with its section's tolerance: attention `|o − ref| ≤ 3e-3 + 3e-3·|ref|` on every element (section 5; the scores here have a standard deviation of about 2, between section 5's `normal` and `peaked` inputs); GEMM section 4's bound `|C − ref| ≤ γ·Σ_k |a||b|`, `γ = 2·K·2^-22`, on 64 sampled elements, plus `2^-11·(|ref| + γ·Σ_k |a||b|)` for `torch_linear`'s fp16 output; LayerNorm `|y − ref| ≤ 2e-3 + 2e-3·|ref|` on every element (section 3, fp16). The result is the row's `checked` (TESTING T7.3).
3. *What ran.* The CUDA kernels of one call of every row are listed with the PyTorch profiler (`kernels`: name, launches, total time of that call). A `trt` row must list kernels and none of PyTorch's (names containing `at::`, `pytorch_flash::`, `cunn_` or `fmha_cutlass`), so that a TensorRT number cannot come from PyTorch code. The engine inspector's layer list goes into the build record.

**Timing.** Section 6: 10 untimed calls, then 50 calls with one CUDA event pair each; median and percentiles by the index rule of `stats_of` (median included, as `bench/softmax_long_torch.py`). No L2 flush: the block, the attention and the GEMMs are compute-bound; the LayerNorm part's input and output, 16 MiB each, fit in the 48 MB L2 as they do inside the block, so its rows are times, not bandwidths, and get no GB/s or % of copy. Clocks locked as in section 6 (810 MHz, 6251 MHz), `scripts/gpu_trace.sh` around the run, clocks and clock-event counters before and after in `meta`. Per row: `part`, `version`, `dtype`, `shape` (block `4x2048x1024`, attention `4x16x2048x64`, GEMM `MxNxK`, LayerNorm `8192x1024`), the timing fields, `checked`, `tflops` (not for LayerNorm), and `pct_torch` = median of the part's PyTorch reference / median of the row, in % (a speed as a percentage of PyTorch's, like `pct_cublas`): `torch_eager` for the block, `torch_sdpa` for the attention, `torch_mm_f32` for a GEMM, `torch_layer_norm` for LayerNorm.

**Results files.** `results/locked/trt-block-build.json` (`bench/trt_block.py build`): versions, for each engine the ONNX graph's SHA-256 and operator counts, the parser's messages, the build time, the engine's size and SHA-256, its inputs and outputs, and the inspector's layer list; or `status: "not completed"` with the error. `results/locked/trt-block.json` (`bench/trt_block.py run`): `status`, the rows, the block check (`accuracy`: maximum and RMS error against the fp64 key of `trt` and `torch_eager`, and the verdict), the kernels of each row, and the versions.

**Stop line.** Done when both engines are built, TESTING 13 passes on the L4, and the rows are written under the locked clock. The export path, the builder settings, the shapes and the checks are fixed here, before any engine of the block is built. If TensorRT rejects the graph or the build fails, the messages go into the build record with `status: "not completed"`; one other export path (the TorchScript exporter, `dynamo=False`, same opset) may then be tried, and is recorded either way; beyond that the step stops and no TensorRT number is published. If the block engine fails check 1, its rows are written with `checked: false` (README shows `[X]`), the errors stay in the file, and the bounds are not changed.
