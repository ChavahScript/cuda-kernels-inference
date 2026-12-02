// SPEC 2: numerically stable row softmax, fp32 and fp16 (fp32 arithmetic).
// Not implemented yet (docs/PLAN.md M1).
#include "common.cuh"

extern "C" int ck_softmax_rows_f32(const float* /*x*/, float* /*y*/, int /*rows*/, int /*cols*/,
                                   void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}

extern "C" int ck_softmax_rows_f16(const void* /*x*/, void* /*y*/, int /*rows*/, int /*cols*/,
                                   void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}
