// SPEC 14: softmax over long rows, each row split across blocks. Stub: the tests of TESTING 12
// come before the kernel (CLAUDE.md), and fail against this stub.
#include "common.cuh"

extern "C" size_t ck_softmax_long_workspace_bytes(int, int) { return 0; }

extern "C" int ck_softmax_long_f32(const float*, float*, int, int, void*, size_t, void*) {
  return CK_ERR_NOT_IMPLEMENTED;
}

extern "C" int ck_softmax_long_f16(const void*, void*, int, int, void*, size_t, void*) {
  return CK_ERR_NOT_IMPLEMENTED;
}
