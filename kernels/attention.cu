// SPEC 5: attention forward, [B, H, S, 64] fp16, scale 1/sqrt(64), optional causal mask.
//   naive: scores in an fp32 workspace, row softmax, then P*V.
//   fused: one kernel with online softmax (FlashAttention style); S x S never in memory.
// Not implemented yet (docs/PLAN.md M3).
#include "common.cuh"

extern "C" size_t ck_attention_naive_workspace_bytes(int B, int H, int S) {
  if (B < 1 || H < 1 || S < 1) return 0;
  return sizeof(float) * static_cast<size_t>(B) * H * S * S;
}

extern "C" int ck_attention_naive_f16(const void* /*q*/, const void* /*k*/, const void* /*v*/,
                                      void* /*o*/, int /*B*/, int /*H*/, int /*S*/,
                                      int /*causal*/, float* /*workspace*/, void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}

extern "C" int ck_attention_fused_f16(const void* /*q*/, const void* /*k*/, const void* /*v*/,
                                      void* /*o*/, int /*B*/, int /*H*/, int /*S*/,
                                      int /*causal*/, void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}
