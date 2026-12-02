// SPEC 3: LayerNorm forward, fp32 and fp16 (fp32 statistics, two-pass or Welford).
// Not implemented yet (docs/PLAN.md M1).
#include "common.cuh"

extern "C" int ck_layernorm_f32(const float* /*x*/, const float* /*gamma*/,
                                const float* /*beta*/, float* /*y*/, int /*rows*/, int /*cols*/,
                                float /*eps*/, void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}

extern "C" int ck_layernorm_f16(const void* /*x*/, const void* /*gamma*/, const void* /*beta*/,
                                void* /*y*/, int /*rows*/, int /*cols*/, float /*eps*/,
                                void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}
