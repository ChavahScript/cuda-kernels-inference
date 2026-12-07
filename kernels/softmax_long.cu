// SPEC 14: the softmax of SPEC 2 for long rows, each row split across blocks; fp32 and fp16
// storage, fp32 arithmetic.
//
// A row is cut into chunks of kChunk columns, and one block owns one chunk. Two kernels per group
// of rows; the stream order between them is the only synchronisation between blocks:
//   pass 1, stats_kernel: one read of the chunk gives its maximum m and s = sum exp(x - m);
//   pass 2, write_kernel: every block merges the (m, s) pairs of all chunks of its row into the
//     row's maximum M = max m_k and sum S = sum s_k * exp(m_k - M), reads its chunk again and
//     writes exp(x - M) / S.
// Rows go through in groups of at most kGroupBytes of input, pass 1 then pass 2 for each group,
// so that pass 2 finds its chunk still in the L2 cache and DRAM sees about one read and one write
// per element.
#include <algorithm>

#include "common.cuh"

namespace {

constexpr int kThreads = 256;                     // threads per block, 8 warps
constexpr int kPerThread = 16;                    // elements of the chunk per thread, in registers
constexpr int kChunk = kThreads * kPerThread;     // columns per block: 4096
constexpr size_t kGroupBytes = size_t(12) << 20;  // input per group of rows: a quarter of the L2

// First element of chunk `chunk` of row `row` (rows are packed, `cols` elements apart).
__device__ inline int64_t chunk_offset(int row, int chunk, int cols) {
  return static_cast<int64_t>(row) * cols + static_cast<int64_t>(chunk) * kChunk;
}

// Columns in chunk `chunk` of a row: kChunk, except for a shorter last chunk.
__device__ inline int chunk_length(int chunk, int cols) {
  return min(kChunk, cols - chunk * kChunk);
}

// This thread's elements of a chunk: element j is column threadIdx.x + j * kThreads, so the 32
// lanes of a warp read 32 consecutive elements per load. Columns past the chunk read as -inf,
// which changes neither the maximum nor the sum.
template <typename T>
__device__ inline void load_chunk(const T* xc, int len, float (&v)[kPerThread]) {
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = threadIdx.x + j * kThreads;
    v[j] = c < len ? ck_to_float(xc[c]) : -INFINITY;
  }
}

// Pass 1. Block b of a group owns chunk b % chunks of row b / chunks (rows counted from the
// group's first row) and writes the pair (m, s) of its chunk to partial[b].
template <typename T>
__global__ void __launch_bounds__(kThreads)
    stats_kernel(const T* x, int cols, int chunks, float2* partial) {
  __shared__ float scratch[kWarpSize];
  const int row = blockIdx.x / chunks;
  const int chunk = blockIdx.x % chunks;
  float v[kPerThread];
  load_chunk(x + chunk_offset(row, chunk, cols), chunk_length(chunk, cols), v);

  // Maximum of the chunk.
  float m = -INFINITY;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) m = fmaxf(m, v[j]);
  m = ck_block_max(m, scratch);

  // Sum of exp(x - m) over the chunk, from the same registers: nothing is rescaled. A chunk of
  // only -inf has m = -inf and the sum 0 (exp(-inf - -inf) would be NaN). The branch is the same
  // for every thread of the block, and all of them reach the block sum.
  float s = 0.0f;
  if (m != -INFINITY) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) s += expf(v[j] - m);
  }
  s = ck_block_sum(s, scratch);
  if (threadIdx.x == 0) partial[blockIdx.x] = make_float2(m, s);
}

// Pass 2. The same blocks as pass 1.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    write_kernel(const T* x, T* y, int cols, int chunks, const float2* partial) {
  __shared__ float scratch[kWarpSize];
  const int row = blockIdx.x / chunks;
  const int chunk = blockIdx.x % chunks;
  const int64_t offset = chunk_offset(row, chunk, cols);
  const int len = chunk_length(chunk, cols);

  // The chunk's loads go out first, so they are in flight while the row's pairs are merged.
  float v[kPerThread];
  load_chunk(x + offset, len, v);

  // Row maximum M = max_k m_k, then S = sum_k s_k * exp(m_k - M): each chunk sum is rescaled
  // once. Every block of the row reads the same pairs in the same order and does the same
  // arithmetic, so all of them get the same M and S. A chunk of only -inf (m_k = -inf, s_k = 0)
  // adds 0 * exp(-inf) = 0; M is finite because a row keeps a finite entry (SPEC 2).
  const float2* pairs = partial + static_cast<int64_t>(row) * chunks;
  float M = -INFINITY;
  for (int k = threadIdx.x; k < chunks; k += kThreads) M = fmaxf(M, pairs[k].x);
  M = ck_block_max(M, scratch);
  float S = 0.0f;
  for (int k = threadIdx.x; k < chunks; k += kThreads) S += pairs[k].y * expf(pairs[k].x - M);
  S = ck_block_sum(S, scratch);

  // Outputs, one rounding to the storage type at the end.
  T* yc = y + offset;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = threadIdx.x + j * kThreads;
    if (c < len) ck_store(&yc[c], expf(v[j] - M) / S);
  }
}

bool sizes_valid(int rows, int cols) {
  return rows >= 1 && rows <= (1 << 20) && cols >= 1 && cols <= (1 << 24);
}

int chunks_per_row(int cols) { return ck_ceil_div(cols, kChunk); }

// Rows per group for elements of `elem_bytes` bytes: as many whole rows as fit in kGroupBytes,
// at least one, at most `rows`.
int rows_per_group(int rows, int cols, size_t elem_bytes) {
  const size_t fit = kGroupBytes / (static_cast<size_t>(cols) * elem_bytes);
  return static_cast<int>(std::max<size_t>(1, std::min<size_t>(fit, static_cast<size_t>(rows))));
}

// One group after the other: pass 1, then pass 2, on the caller's stream. Every group reuses the
// same pairs in the workspace; stream order keeps the next group's pass 1 behind this pass 2.
template <typename T>
int launch(const T* x, T* y, int rows, int cols, float2* partial, cudaStream_t stream) {
  const int chunks = chunks_per_row(cols);
  const int group = rows_per_group(rows, cols, sizeof(T));
  for (int first = 0; first < rows; first += group) {
    const int n = std::min(group, rows - first);
    const int64_t offset = static_cast<int64_t>(first) * cols;
    const unsigned blocks = static_cast<unsigned>(n) * static_cast<unsigned>(chunks);
    stats_kernel<T><<<blocks, kThreads, 0, stream>>>(x + offset, cols, chunks, partial);
    int status = ck_launch_status();
    if (status != 0) return status;
    write_kernel<T><<<blocks, kThreads, 0, stream>>>(x + offset, y + offset, cols, chunks, partial);
    status = ck_launch_status();
    if (status != 0) return status;
  }
  return 0;
}

bool valid(const void* x, const void* y, int rows, int cols, const void* workspace,
           size_t workspace_bytes) {
  return x != nullptr && y != nullptr && x != y && sizes_valid(rows, cols) &&
         workspace != nullptr && workspace_bytes >= ck_softmax_long_workspace_bytes(rows, cols);
}

}  // namespace

// The pairs of one group, 8 bytes per chunk. Counted with 2-byte elements, whose groups hold the
// most rows, so the same size serves fp32 too.
extern "C" size_t ck_softmax_long_workspace_bytes(int rows, int cols) {
  if (!sizes_valid(rows, cols)) return 0;
  return sizeof(float2) * static_cast<size_t>(rows_per_group(rows, cols, sizeof(__half))) *
         static_cast<size_t>(chunks_per_row(cols));
}

extern "C" int ck_softmax_long_f32(const float* x, float* y, int rows, int cols, void* workspace,
                                   size_t workspace_bytes, void* stream) {
  if (!valid(x, y, rows, cols, workspace, workspace_bytes)) return CK_ERR_INVALID;
  return launch<float>(x, y, rows, cols, static_cast<float2*>(workspace), ck_stream(stream));
}

extern "C" int ck_softmax_long_f16(const void* x, void* y, int rows, int cols, void* workspace,
                                   size_t workspace_bytes, void* stream) {
  if (!valid(x, y, rows, cols, workspace, workspace_bytes)) return CK_ERR_INVALID;
  return launch<__half>(static_cast<const __half*>(x), static_cast<__half*>(y), rows, cols,
                        static_cast<float2*>(workspace), ck_stream(stream));
}
