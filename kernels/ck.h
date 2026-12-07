/* C API of every kernel in this repository. See docs/SPEC.md section 0.
 *
 * All pointers are device pointers. `stream` is a cudaStream_t passed as void*
 * (NULL = default stream). Calls are asynchronous and return 0, CK_ERR_INVALID,
 * CK_ERR_NOT_IMPLEMENTED, or a positive cudaError_t from the launch.
 * fp16 data is IEEE binary16 (__half) passed as void*. All matrices are row-major. */
#ifndef CK_H
#define CK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CK_OK 0
#define CK_ERR_INVALID (-1)
#define CK_ERR_NOT_IMPLEMENTED (-2)

/* SPEC 1: out[0] = sum of x[0..n). n may be 0. Deterministic. */
size_t ck_reduce_sum_f32_workspace_bytes(int64_t n);
int ck_reduce_sum_f32(const float* x, int64_t n, float* out, void* workspace,
                      size_t workspace_bytes, void* stream);

/* SPEC 2: numerically stable softmax over each row of a rows x cols matrix. */
int ck_softmax_rows_f32(const float* x, float* y, int rows, int cols, void* stream);
int ck_softmax_rows_f16(const void* x, void* y, int rows, int cols, void* stream);

/* SPEC 14: the softmax of SPEC 2 for long rows (up to 2^24 columns), each row split across
 * blocks. `workspace`: device memory of at least ck_softmax_long_workspace_bytes(rows, cols)
 * bytes (the same size serves both dtypes). Deterministic. */
size_t ck_softmax_long_workspace_bytes(int rows, int cols);
int ck_softmax_long_f32(const float* x, float* y, int rows, int cols, void* workspace,
                        size_t workspace_bytes, void* stream);
int ck_softmax_long_f16(const void* x, void* y, int rows, int cols, void* workspace,
                        size_t workspace_bytes, void* stream);

/* SPEC 3: LayerNorm over the last dimension, biased variance, two-pass or Welford. */
int ck_layernorm_f32(const float* x, const float* gamma, const float* beta, float* y,
                     int rows, int cols, float eps, void* stream);
int ck_layernorm_f16(const void* x, const void* gamma, const void* beta, void* y,
                     int rows, int cols, float eps, void* stream);

/* SPEC 4: C (M x N, fp32) = A (M x K, fp16) * B (K x N, fp16), fp32 accumulate.
 * version: 1 naive, 2 shared-memory tiling, 3 register blocking, 4 tensor cores. */
#define CK_GEMM_NAIVE 1
#define CK_GEMM_SMEM_TILED 2
#define CK_GEMM_REG_BLOCKED 3
#define CK_GEMM_TENSOR_CORE 4
int ck_gemm_f16f32(int version, const void* A, const void* B, float* C, int M, int N, int K,
                   void* stream);

/* SPEC 5: attention forward, Q, K, V, O of shape [B, H, S, 64], fp16, scale 1/sqrt(64).
 * causal = 1 masks key j > query i. */
size_t ck_attention_naive_workspace_bytes(int B, int H, int S);
int ck_attention_naive_f16(const void* q, const void* k, const void* v, void* o, int B, int H,
                           int S, int causal, float* workspace, void* stream);
int ck_attention_fused_f16(const void* q, const void* k, const void* v, void* o, int B, int H,
                           int S, int causal, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* CK_H */
