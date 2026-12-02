// SPEC 1: sum reduction, fp32. Not implemented yet: every entry point returns
// CK_ERR_NOT_IMPLEMENTED until the kernel lands (docs/PLAN.md M1).
#include "common.cuh"

extern "C" size_t ck_reduce_sum_f32_workspace_bytes(int64_t /*n*/) { return 0; }

extern "C" int ck_reduce_sum_f32(const float* /*x*/, int64_t /*n*/, float* /*out*/,
                                 void* /*workspace*/, size_t /*workspace_bytes*/,
                                 void* /*stream*/) {
  return CK_ERR_NOT_IMPLEMENTED;
}
