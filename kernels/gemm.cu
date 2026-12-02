// SPEC 4: GEMM ladder, C (fp32) = A (fp16) * B (fp16), fp32 accumulate, all row-major.
//   v1 naive            one thread per C element, everything from global memory
//   v2 smem_tiled       32x32 tiles of A and B staged in shared memory, one output per thread
//   v3 reg_blocked      128x128x8 block tile, every thread owns an 8x8 block of C in registers
//   v4 tensor_core      128x128x32 block tile, WMMA 16x16x16 fp16 -> fp32 on the tensor cores
// Each version is its own __global__ function. Matrix sizes are arbitrary: tiles that hang
// over an edge are zero-filled in shared memory (v2-v4) or skipped (v1), and stores are
// guarded. Pointers are 256-byte aligned (cudaMalloc), as SPEC 4 says.
#include <mma.h>

#include "common.cuh"

namespace {

// ---------------------------------------------------------------------------------------
// v1: naive. Thread (row, col) walks the K dimension reading A[row, k] and B[k, col].
// ---------------------------------------------------------------------------------------
constexpr int kV1Block = 16;  // 16 x 16 threads per block

__global__ void gemm_v1_naive(const __half* A, const __half* B, float* C, int M, int N, int K) {
  const int row = blockIdx.y * kV1Block + threadIdx.y;
  const int col = blockIdx.x * kV1Block + threadIdx.x;
  if (row >= M || col >= N) return;

  float acc = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float a = __half2float(A[static_cast<size_t>(row) * K + k]);
    const float b = __half2float(B[static_cast<size_t>(k) * N + col]);
    acc = fmaf(a, b, acc);  // the product of two fp16 values is exact in fp32
  }
  C[static_cast<size_t>(row) * N + col] = acc;
}

// ---------------------------------------------------------------------------------------
// v2: shared-memory tiling. A block owns a kTile x kTile tile of C and marches along K in
// steps of kTile: stage one tile of A and one of B, multiply them, move on.
// ---------------------------------------------------------------------------------------
constexpr int kTile = 32;  // 32 x 32 threads per block (1024)

__global__ void gemm_v2_smem_tiled(const __half* A, const __half* B, float* C, int M, int N,
                                   int K) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += kTile) {
    // Stage: thread (ty, tx) loads A[row, k0 + tx] and B[k0 + ty, col]; outside the matrix
    // the tile holds zeros, which add nothing to the sums.
    const int a_k = k0 + threadIdx.x;
    const int b_k = k0 + threadIdx.y;
    tile_a[threadIdx.y][threadIdx.x] =
        (row < M && a_k < K) ? __half2float(A[static_cast<size_t>(row) * K + a_k]) : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] =
        (b_k < K && col < N) ? __half2float(B[static_cast<size_t>(b_k) * N + col]) : 0.0f;
    __syncthreads();

    // Multiply the two staged tiles.
    for (int kk = 0; kk < kTile; ++kk)
      acc = fmaf(tile_a[threadIdx.y][kk], tile_b[kk][threadIdx.x], acc);
    __syncthreads();  // everyone is done reading before the next stage overwrites the tiles
  }
  if (row < M && col < N) C[static_cast<size_t>(row) * N + col] = acc;
}

// ---------------------------------------------------------------------------------------
// v3: register blocking. Block tile kV3BM x kV3BN, K step kV3BK. The 256 threads form a
// 16 x 16 grid; thread (ty, tx) owns the 8 x 8 outputs at rows ty + 16*i and columns
// tx + 16*j (interleaved, so that a warp reads consecutive shared-memory words: no bank
// conflicts). Per K step a thread loads 8 values of A and 8 of B into registers and does 64
// FMAs: 4 FMAs per shared-memory load instead of 1 in v2.
// ---------------------------------------------------------------------------------------
constexpr int kV3BM = 128;
constexpr int kV3BN = 128;
constexpr int kV3BK = 8;
constexpr int kV3TM = 8;
constexpr int kV3TN = 8;
constexpr int kV3GridX = kV3BN / kV3TN;  // 16 threads across
constexpr int kV3GridY = kV3BM / kV3TM;  // 16 threads down
constexpr int kV3Threads = kV3GridX * kV3GridY;
constexpr int kV3AStride = kV3BM + 4;  // padding: the transposed stores below conflict otherwise
static_assert(kV3BM * kV3BK % kV3Threads == 0 && kV3BK * kV3BN % kV3Threads == 0, "tile loads");

__global__ void __launch_bounds__(kV3Threads)
    gemm_v3_reg_blocked(const __half* A, const __half* B, float* C, int M, int N, int K) {
  __shared__ float tile_a[kV3BK][kV3AStride];  // A tile stored transposed: [k][row]
  __shared__ float tile_b[kV3BK][kV3BN];       // B tile: [k][col]
  const int tx = threadIdx.x % kV3GridX;
  const int ty = threadIdx.x / kV3GridX;
  const int block_row = blockIdx.y * kV3BM;
  const int block_col = blockIdx.x * kV3BN;

  float acc[kV3TM][kV3TN] = {};
  for (int k0 = 0; k0 < K; k0 += kV3BK) {
    // Stage A: kV3BM x kV3BK values, each thread loads kV3BM*kV3BK/kV3Threads of them.
    for (int n = 0; n < kV3BM * kV3BK / kV3Threads; ++n) {
      const int idx = threadIdx.x + n * kV3Threads;
      const int r = idx / kV3BK;
      const int c = idx % kV3BK;
      const int gr = block_row + r;
      const int gk = k0 + c;
      tile_a[c][r] = (gr < M && gk < K) ? __half2float(A[static_cast<size_t>(gr) * K + gk]) : 0.0f;
    }
    // Stage B: kV3BK x kV3BN values.
    for (int n = 0; n < kV3BK * kV3BN / kV3Threads; ++n) {
      const int idx = threadIdx.x + n * kV3Threads;
      const int r = idx / kV3BN;
      const int c = idx % kV3BN;
      const int gk = k0 + r;
      const int gc = block_col + c;
      tile_b[r][c] = (gk < K && gc < N) ? __half2float(B[static_cast<size_t>(gk) * N + gc]) : 0.0f;
    }
    __syncthreads();

    // Multiply: per k, an outer product of this thread's 8 A values and 8 B values.
    for (int kk = 0; kk < kV3BK; ++kk) {
      float a_reg[kV3TM];
      float b_reg[kV3TN];
#pragma unroll
      for (int i = 0; i < kV3TM; ++i) a_reg[i] = tile_a[kk][ty + kV3GridY * i];
#pragma unroll
      for (int j = 0; j < kV3TN; ++j) b_reg[j] = tile_b[kk][tx + kV3GridX * j];
#pragma unroll
      for (int i = 0; i < kV3TM; ++i)
#pragma unroll
        for (int j = 0; j < kV3TN; ++j) acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
    }
    __syncthreads();
  }

  // Write the 8 x 8 block, skipping what hangs over the edge.
#pragma unroll
  for (int i = 0; i < kV3TM; ++i) {
    const int gr = block_row + ty + kV3GridY * i;
#pragma unroll
    for (int j = 0; j < kV3TN; ++j) {
      const int gc = block_col + tx + kV3GridX * j;
      if (gr < M && gc < N) C[static_cast<size_t>(gr) * N + gc] = acc[i][j];
    }
  }
}

// ---------------------------------------------------------------------------------------
// v4: tensor cores through WMMA. Block tile 128 x 128, K step 32, 8 warps arranged 2 x 4;
// each warp owns a 64 x 32 piece of C = 4 x 2 accumulator fragments of 16 x 16. Per K step
// the block stages a 128 x 32 tile of A and a 32 x 128 tile of B (fp16) in shared memory,
// then each warp loads its fragments and issues 2 K-slices x 8 fragment multiplies.
// Shared rows are padded by 8 halves (16 bytes) against bank conflicts; the padded leading
// dimensions stay multiples of 8 halves, which WMMA requires.
// ---------------------------------------------------------------------------------------
constexpr int kV4BM = 128;
constexpr int kV4BN = 128;
constexpr int kV4BK = 32;
constexpr int kV4WarpsM = 2;
constexpr int kV4WarpsN = 4;
constexpr int kV4Threads = kV4WarpsM * kV4WarpsN * kWarpSize;  // 256
constexpr int kV4WarpTileM = kV4BM / kV4WarpsM;                // 64
constexpr int kV4WarpTileN = kV4BN / kV4WarpsN;                // 32
constexpr int kFragSize = 16;                                  // WMMA is 16 x 16 x 16
constexpr int kV4FragsM = kV4WarpTileM / kFragSize;            // 4
constexpr int kV4FragsN = kV4WarpTileN / kFragSize;            // 2
constexpr int kV4ALd = kV4BK + 8;                              // leading dimension of tile A
constexpr int kV4BLd = kV4BN + 8;                              // leading dimension of tile B
constexpr int kV4Vec = 8;  // halves per 16-byte vector load (fast path)
constexpr size_t kV4TileBytes = sizeof(__half) * (kV4BM * kV4ALd + kV4BK * kV4BLd);
constexpr size_t kV4ScratchBytes = sizeof(float) * kFragSize * kFragSize * (kV4Threads / kWarpSize);
constexpr size_t kV4SmemBytes = kV4TileBytes > kV4ScratchBytes ? kV4TileBytes : kV4ScratchBytes;

// Stage A[block_row.., k0..] (128 x 32) into tile_a, zero-filling outside the matrix.
// kVec: K is a multiple of 8, so a 16-byte load of 8 consecutive halves never straddles the
// end of a row and is aligned; otherwise every element is loaded on its own.
template <bool kVec>
__device__ void v4_stage_a(const __half* A, __half* tile_a, int block_row, int k0, int M, int K) {
  if constexpr (kVec) {
    for (int idx = threadIdx.x; idx < kV4BM * kV4BK / kV4Vec; idx += kV4Threads) {
      const int r = idx / (kV4BK / kV4Vec);
      const int c = (idx % (kV4BK / kV4Vec)) * kV4Vec;
      const int gr = block_row + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < M && k0 + c < K)
        v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gr) * K + k0 + c);
      *reinterpret_cast<uint4*>(tile_a + r * kV4ALd + c) = v;
    }
  } else {
    for (int idx = threadIdx.x; idx < kV4BM * kV4BK; idx += kV4Threads) {
      const int r = idx / kV4BK;
      const int c = idx % kV4BK;
      const int gr = block_row + r;
      tile_a[r * kV4ALd + c] = (gr < M && k0 + c < K) ? A[static_cast<size_t>(gr) * K + k0 + c]
                                                     : __float2half(0.0f);
    }
  }
}

// Stage B[k0.., block_col..] (32 x 128) into tile_b. kVec: N is a multiple of 8.
template <bool kVec>
__device__ void v4_stage_b(const __half* B, __half* tile_b, int block_col, int k0, int N, int K) {
  if constexpr (kVec) {
    for (int idx = threadIdx.x; idx < kV4BK * kV4BN / kV4Vec; idx += kV4Threads) {
      const int r = idx / (kV4BN / kV4Vec);
      const int c = (idx % (kV4BN / kV4Vec)) * kV4Vec;
      const int gc = block_col + c;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (k0 + r < K && gc < N)
        v = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(k0 + r) * N + gc);
      *reinterpret_cast<uint4*>(tile_b + r * kV4BLd + c) = v;
    }
  } else {
    for (int idx = threadIdx.x; idx < kV4BK * kV4BN; idx += kV4Threads) {
      const int r = idx / kV4BN;
      const int c = idx % kV4BN;
      const int gc = block_col + c;
      tile_b[r * kV4BLd + c] = (k0 + r < K && gc < N) ? B[static_cast<size_t>(k0 + r) * N + gc]
                                                     : __float2half(0.0f);
    }
  }
}

template <bool kVec>
__global__ void __launch_bounds__(kV4Threads)
    gemm_v4_tensor_core(const __half* A, const __half* B, float* C, int M, int N, int K) {
  namespace wmma = nvcuda::wmma;
  // One shared buffer, used first for the two input tiles, then (after the K loop) as the
  // staging area for edge fragments of C.
  __shared__ __align__(128) unsigned char smem[kV4SmemBytes];
  __half* tile_a = reinterpret_cast<__half*>(smem);
  __half* tile_b = tile_a + kV4BM * kV4ALd;

  const int warp = threadIdx.x / kWarpSize;
  const int warp_m = warp / kV4WarpsN;
  const int warp_n = warp % kV4WarpsN;
  const int block_row = blockIdx.y * kV4BM;
  const int block_col = blockIdx.x * kV4BN;

  wmma::fragment<wmma::accumulator, kFragSize, kFragSize, kFragSize, float> acc[kV4FragsM][kV4FragsN];
#pragma unroll
  for (int i = 0; i < kV4FragsM; ++i)
#pragma unroll
    for (int j = 0; j < kV4FragsN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int k0 = 0; k0 < K; k0 += kV4BK) {
    v4_stage_a<kVec>(A, tile_a, block_row, k0, M, K);
    v4_stage_b<kVec>(B, tile_b, block_col, k0, N, K);
    __syncthreads();

    // Each 16-wide slice of the K step: load this warp's A and B fragments, multiply all pairs.
#pragma unroll
    for (int kk = 0; kk < kV4BK; kk += kFragSize) {
      wmma::fragment<wmma::matrix_a, kFragSize, kFragSize, kFragSize, __half, wmma::row_major> a[kV4FragsM];
      wmma::fragment<wmma::matrix_b, kFragSize, kFragSize, kFragSize, __half, wmma::row_major> b[kV4FragsN];
#pragma unroll
      for (int i = 0; i < kV4FragsM; ++i)
        wmma::load_matrix_sync(a[i], tile_a + (warp_m * kV4WarpTileM + i * kFragSize) * kV4ALd + kk,
                               kV4ALd);
#pragma unroll
      for (int j = 0; j < kV4FragsN; ++j)
        wmma::load_matrix_sync(b[j], tile_b + kk * kV4BLd + warp_n * kV4WarpTileN + j * kFragSize,
                               kV4BLd);
#pragma unroll
      for (int i = 0; i < kV4FragsM; ++i)
#pragma unroll
        for (int j = 0; j < kV4FragsN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();  // before the next stage (or the epilogue) reuses the shared buffer
  }

  // Epilogue. A fragment entirely inside C, with 32-byte alignment (N a multiple of 8), is
  // stored straight to global memory. Any other fragment goes through this warp's 16 x 16
  // staging area in shared memory and is copied element by element with bounds checks.
  float* scratch = reinterpret_cast<float*>(smem) + warp * kFragSize * kFragSize;
  const int lane = threadIdx.x % kWarpSize;
#pragma unroll
  for (int i = 0; i < kV4FragsM; ++i) {
#pragma unroll
    for (int j = 0; j < kV4FragsN; ++j) {
      const int row0 = block_row + warp_m * kV4WarpTileM + i * kFragSize;
      const int col0 = block_col + warp_n * kV4WarpTileN + j * kFragSize;
      if (row0 >= M || col0 >= N) continue;  // whole fragment outside C (warp-uniform)
      if (row0 + kFragSize <= M && col0 + kFragSize <= N && N % 8 == 0) {
        wmma::store_matrix_sync(C + static_cast<size_t>(row0) * N + col0, acc[i][j], N,
                                wmma::mem_row_major);
      } else {
        wmma::store_matrix_sync(scratch, acc[i][j], kFragSize, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < kFragSize * kFragSize; e += kWarpSize) {
          const int r = row0 + e / kFragSize;
          const int c = col0 + e % kFragSize;
          if (r < M && c < N) C[static_cast<size_t>(r) * N + c] = scratch[e];
        }
        __syncwarp();
      }
    }
  }
}

}  // namespace

extern "C" int ck_gemm_f16f32(int version, const void* A, const void* B, float* C, int M, int N,
                              int K, void* stream) {
  if (version < CK_GEMM_NAIVE || version > CK_GEMM_TENSOR_CORE) return CK_ERR_INVALID;
  if (A == nullptr || B == nullptr || C == nullptr) return CK_ERR_INVALID;
  if (M < 1 || N < 1 || K < 1 || M > 16384 || N > 16384 || K > 16384) return CK_ERR_INVALID;

  const __half* a = static_cast<const __half*>(A);
  const __half* b = static_cast<const __half*>(B);
  cudaStream_t s = ck_stream(stream);
  switch (version) {
    case CK_GEMM_NAIVE:
      gemm_v1_naive<<<dim3(ck_ceil_div(N, kV1Block), ck_ceil_div(M, kV1Block)),
                      dim3(kV1Block, kV1Block), 0, s>>>(a, b, C, M, N, K);
      break;
    case CK_GEMM_SMEM_TILED:
      gemm_v2_smem_tiled<<<dim3(ck_ceil_div(N, kTile), ck_ceil_div(M, kTile)), dim3(kTile, kTile),
                           0, s>>>(a, b, C, M, N, K);
      break;
    case CK_GEMM_REG_BLOCKED:
      gemm_v3_reg_blocked<<<dim3(ck_ceil_div(N, kV3BN), ck_ceil_div(M, kV3BM)), kV3Threads, 0,
                            s>>>(a, b, C, M, N, K);
      break;
    default: {  // CK_GEMM_TENSOR_CORE
      const dim3 grid(ck_ceil_div(N, kV4BN), ck_ceil_div(M, kV4BM));
      if (K % kV4Vec == 0 && N % kV4Vec == 0)
        gemm_v4_tensor_core<true><<<grid, kV4Threads, 0, s>>>(a, b, C, M, N, K);
      else
        gemm_v4_tensor_core<false><<<grid, kV4Threads, 0, s>>>(a, b, C, M, N, K);
    }
  }
  return ck_launch_status();
}
