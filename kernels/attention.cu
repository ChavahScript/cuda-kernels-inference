// SPEC 5: attention forward, Q, K, V, O of shape [B, H, S, 64] fp16, scale 1/sqrt(64) = 0.125,
// optional causal mask (key j > query i is masked).
//   naive: three kernels. Scores (fp32, S x S per head) in a workspace, row softmax in place,
//          then P * V. The score matrix lives in global memory.
//   fused: one kernel, FlashAttention style. A block owns 64 query rows of one (b, h) and
//          loops over tiles of 64 keys, keeping a running row maximum, a running denominator
//          and an unnormalised output in registers. The S x S matrix never exists.
#include "common.cuh"

namespace {

constexpr int kHeadDim = 64;
constexpr float kScale = 0.125f;  // 1 / sqrt(kHeadDim)
constexpr int kMaxBatchHeads = 1024;
constexpr int kMaxSeq = 8192;

bool valid(const void* q, const void* k, const void* v, const void* o, int B, int H, int S,
           int causal) {
  return q != nullptr && k != nullptr && v != nullptr && o != nullptr && B >= 1 && H >= 1 &&
         static_cast<int64_t>(B) * H <= kMaxBatchHeads && S >= 1 && S <= kMaxSeq &&
         (causal == 0 || causal == 1);
}

// ---------------------------------------------------------------------------------------
// Naive, step 1: scores[bh, i, j] = scale * dot(Q[bh, i, :], K[bh, j, :]), -inf where masked.
// One thread per score, 16 x 16 threads per block, everything from global memory.
// ---------------------------------------------------------------------------------------
constexpr int kScoreBlock = 16;

__global__ void scores_kernel(const __half* q, const __half* k, float* scores, int S, int causal) {
  const int j = blockIdx.x * kScoreBlock + threadIdx.x;
  const int i = blockIdx.y * kScoreBlock + threadIdx.y;
  const size_t bh = blockIdx.z;
  if (i >= S || j >= S) return;

  float value = -INFINITY;
  if (!(causal && j > i)) {
    const __half* qi = q + (bh * S + i) * kHeadDim;
    const __half* kj = k + (bh * S + j) * kHeadDim;
    float dot = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) dot = fmaf(__half2float(qi[d]), __half2float(kj[d]), dot);
    value = kScale * dot;
  }
  scores[(bh * S + i) * S + j] = value;
}

// ---------------------------------------------------------------------------------------
// Naive, step 3: O[bh, i, d] = sum_j P[bh, i, j] * V[bh, j, d]. One thread per output value;
// the 64 threads of a row (threadIdx.x = d) read the same P value and 64 consecutive V values.
// With the causal mask every P[i, j > i] is exactly 0, so the loop stops at the diagonal.
// ---------------------------------------------------------------------------------------
constexpr int kPvRows = 4;  // query rows per block

__global__ void pv_kernel(const float* probs, const __half* v, __half* o, int S, int causal) {
  const int d = threadIdx.x;
  const int i = blockIdx.x * kPvRows + threadIdx.y;
  const size_t bh = blockIdx.y;
  if (i >= S) return;

  const float* p = probs + (bh * S + i) * S;
  const int j_end = causal ? i + 1 : S;
  float acc = 0.0f;
  for (int j = 0; j < j_end; ++j) acc = fmaf(p[j], __half2float(v[(bh * S + j) * kHeadDim + d]), acc);
  o[(bh * S + i) * kHeadDim + d] = __float2half_rn(acc);
}

// ---------------------------------------------------------------------------------------
// Fused kernel. Block = 256 threads as a 16 x 16 grid (tx fastest, so each warp holds two
// values of ty and 16 of tx). The block owns kBr = 64 query rows and sees kBc = 64 keys per
// step. Thread (ty, tx) owns the 4 x 4 entries of the 64 x 64 score tile at rows ty + 16*a
// and columns tx + 16*b, and the 4 x 4 entries of the 64 x 64 output tile at rows ty + 16*a
// and head dimensions tx + 16*b. The 16 threads of one ty value (consecutive lanes of a
// warp) share the rows, so row maxima and sums are shuffles over groups of 16 lanes.
//
// Online softmax per row, for each key tile: m_new = max(m, tile max); p = exp(s - m_new);
// the old output and denominator are scaled by exp(m - m_new); l = l*corr + sum p;
// O = O*corr + P*V. At the end O / l.
//
// P is kept in fp32 (not rounded to fp16) before P*V; scores, P and the accumulator are all
// fp32, only Q, K, V and the output are fp16. All arithmetic is on CUDA cores (PLAN: not done:
// tensor cores in this kernel).
// ---------------------------------------------------------------------------------------
constexpr int kBr = 64;
constexpr int kBc = 64;
constexpr int kGrid = 16;                 // threads per side
constexpr int kThreads = kGrid * kGrid;   // 256
constexpr int kPer = kBr / kGrid;         // 4 rows / columns per thread
static_assert(kBr == kBc && kBc == kHeadDim, "the thread mapping assumes square 64 tiles");
constexpr int kQkStride = kHeadDim + 2;   // halves per row of Q and K tiles: 33 words, so that
                                          // 16 lanes reading 16 different rows hit 16 banks
constexpr int kPStride = kBc + 1;         // floats per row of the P tile (same reason)

__global__ void __launch_bounds__(kThreads)
    attention_fused_kernel(const __half* q, const __half* k, const __half* v, __half* o, int S,
                           int causal) {
  __shared__ __half tile_q[kBr * kQkStride];
  __shared__ __half tile_k[kBc * kQkStride];
  __shared__ __half tile_v[kBc * kHeadDim];
  __shared__ float tile_p[kBr * kPStride];

  const int tx = threadIdx.x % kGrid;
  const int ty = threadIdx.x / kGrid;
  const size_t base = static_cast<size_t>(blockIdx.y) * S * kHeadDim;  // start of this (b, h)
  const int q0 = blockIdx.x * kBr;                                     // first query row

  // Stage Q once (rows past the end are zero; their results are never stored).
  for (int idx = threadIdx.x; idx < kBr * kHeadDim; idx += kThreads) {
    const int r = idx / kHeadDim;
    const int d = idx % kHeadDim;
    tile_q[r * kQkStride + d] =
        (q0 + r < S) ? q[base + static_cast<size_t>(q0 + r) * kHeadDim + d] : __float2half(0.0f);
  }

  float m[kPer];                // running row maximum
  float l[kPer];                // running denominator
  float out[kPer][kPer] = {};   // running unnormalised output
#pragma unroll
  for (int a = 0; a < kPer; ++a) {
    m[a] = -INFINITY;
    l[a] = 0.0f;
  }

  // Causal: key tiles that start after this block's last query row are skipped entirely.
  const int kv_end = causal ? min(S, q0 + kBr) : S;
  for (int k0 = 0; k0 < kv_end; k0 += kBc) {
    // Stage K and V tiles (zero past the end of the sequence).
    for (int idx = threadIdx.x; idx < kBc * kHeadDim; idx += kThreads) {
      const int r = idx / kHeadDim;
      const int d = idx % kHeadDim;
      const bool in = k0 + r < S;
      const size_t src = base + static_cast<size_t>(k0 + r) * kHeadDim + d;
      tile_k[r * kQkStride + d] = in ? k[src] : __float2half(0.0f);
      tile_v[r * kHeadDim + d] = in ? v[src] : __float2half(0.0f);
    }
    __syncthreads();

    // Scores s[a][b] = scale * Q[ty + 16a, :] . K[tx + 16b, :]
    float s[kPer][kPer] = {};
    for (int d = 0; d < kHeadDim; ++d) {
      float qa[kPer];
      float kb[kPer];
#pragma unroll
      for (int a = 0; a < kPer; ++a) qa[a] = __half2float(tile_q[(ty + kGrid * a) * kQkStride + d]);
#pragma unroll
      for (int b = 0; b < kPer; ++b) kb[b] = __half2float(tile_k[(tx + kGrid * b) * kQkStride + d]);
#pragma unroll
      for (int a = 0; a < kPer; ++a)
#pragma unroll
        for (int b = 0; b < kPer; ++b) s[a][b] = fmaf(qa[a], kb[b], s[a][b]);
    }

    // Mask, then online softmax update, one row (index a) at a time.
#pragma unroll
    for (int a = 0; a < kPer; ++a) {
      const int row = q0 + ty + kGrid * a;
      float tile_max = -INFINITY;
#pragma unroll
      for (int b = 0; b < kPer; ++b) {
        const int col = k0 + tx + kGrid * b;
        s[a][b] = (col >= S || (causal && col > row)) ? -INFINITY : s[a][b] * kScale;
        tile_max = fmaxf(tile_max, s[a][b]);
      }
      for (int offset = kGrid / 2; offset > 0; offset >>= 1)
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset, kGrid));

      const float m_new = fmaxf(m[a], tile_max);
      // Nothing unmasked seen yet in this row: keep the state at zero (exp(-inf - -inf) is NaN).
      const bool seen = m_new != -INFINITY;
      const float correction = seen ? expf(m[a] - m_new) : 1.0f;

      float row_sum = 0.0f;
#pragma unroll
      for (int b = 0; b < kPer; ++b) {
        const float p = seen ? expf(s[a][b] - m_new) : 0.0f;
        row_sum += p;
        tile_p[(ty + kGrid * a) * kPStride + tx + kGrid * b] = p;
        out[a][b] *= correction;
      }
      for (int offset = kGrid / 2; offset > 0; offset >>= 1)
        row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset, kGrid);
      l[a] = l[a] * correction + row_sum;
      m[a] = m_new;
    }
    __syncthreads();  // P is complete

    // out[a][b] += sum_j P[ty + 16a, j] * V[j, tx + 16b]
    for (int j = 0; j < kBc; ++j) {
      float pa[kPer];
      float vb[kPer];
#pragma unroll
      for (int a = 0; a < kPer; ++a) pa[a] = tile_p[(ty + kGrid * a) * kPStride + j];
#pragma unroll
      for (int b = 0; b < kPer; ++b) vb[b] = __half2float(tile_v[j * kHeadDim + tx + kGrid * b]);
#pragma unroll
      for (int a = 0; a < kPer; ++a)
#pragma unroll
        for (int b = 0; b < kPer; ++b) out[a][b] = fmaf(pa[a], vb[b], out[a][b]);
    }
    __syncthreads();  // K, V and P are free for the next tile
  }

  // Divide by the denominator once and write fp16.
#pragma unroll
  for (int a = 0; a < kPer; ++a) {
    const int row = q0 + ty + kGrid * a;
    if (row >= S) continue;
#pragma unroll
    for (int b = 0; b < kPer; ++b)
      o[base + static_cast<size_t>(row) * kHeadDim + tx + kGrid * b] =
          __float2half_rn(out[a][b] / l[a]);
  }
}

}  // namespace

extern "C" size_t ck_attention_naive_workspace_bytes(int B, int H, int S) {
  if (B < 1 || H < 1 || S < 1) return 0;
  return sizeof(float) * static_cast<size_t>(B) * H * S * S;
}

extern "C" int ck_attention_naive_f16(const void* q, const void* k, const void* v, void* o, int B,
                                      int H, int S, int causal, float* workspace, void* stream) {
  if (!valid(q, k, v, o, B, H, S, causal) || workspace == nullptr) return CK_ERR_INVALID;
  cudaStream_t s = ck_stream(stream);
  const int bh = B * H;

  scores_kernel<<<dim3(ck_ceil_div(S, kScoreBlock), ck_ceil_div(S, kScoreBlock), bh),
                  dim3(kScoreBlock, kScoreBlock), 0, s>>>(static_cast<const __half*>(q),
                                                          static_cast<const __half*>(k), workspace,
                                                          S, causal);
  int status = ck_launch_status();
  if (status != 0) return status;

  status = ck_softmax_f32_in_place(workspace, static_cast<int64_t>(bh) * S, S, s);
  if (status != 0) return status;

  pv_kernel<<<dim3(ck_ceil_div(S, kPvRows), bh), dim3(kHeadDim, kPvRows), 0, s>>>(
      workspace, static_cast<const __half*>(v), static_cast<__half*>(o), S, causal);
  return ck_launch_status();
}

extern "C" int ck_attention_fused_f16(const void* q, const void* k, const void* v, void* o, int B,
                                      int H, int S, int causal, void* stream) {
  if (!valid(q, k, v, o, B, H, S, causal)) return CK_ERR_INVALID;
  attention_fused_kernel<<<dim3(ck_ceil_div(S, kBr), B * H), kThreads, 0, ck_stream(stream)>>>(
      static_cast<const __half*>(q), static_cast<const __half*>(k),
      static_cast<const __half*>(v), static_cast<__half*>(o), S, causal);
  return ck_launch_status();
}
