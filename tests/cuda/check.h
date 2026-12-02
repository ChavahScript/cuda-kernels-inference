// A small assert framework for the CUDA tests (TESTING.md). No dependencies.
//
//   CK_EXPECT(cond, "message %d", value)   records a failure and continues
//   ck_require_gpu()                        exits 77 (CTest: skipped) without a CUDA device
//   return ck_test_result();                0 if no failure, 1 otherwise
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

inline int& ck_failures() {
  static int n = 0;
  return n;
}

#define CK_EXPECT(cond, ...)                                       \
  do {                                                             \
    if (!(cond)) {                                                 \
      ++ck_failures();                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                           \
      std::fprintf(stderr, "\n");                                  \
    }                                                              \
  } while (0)

#define CK_TEST_CUDA(call)                                                                 \
  do {                                                                                     \
    cudaError_t err_ = (call);                                                             \
    if (err_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_));     \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

// Exit code 77 is reported by CTest as "skipped" (SKIP_RETURN_CODE in CMakeLists.txt).
constexpr int kSkip = 77;

inline void ck_require_gpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::fprintf(stderr, "SKIP: no CUDA device\n");
    std::exit(kSkip);
  }
}

// CK_TEST_SMALL=1 limits every dimension to <= 257 (TESTING 6, compute-sanitizer runs).
inline bool ck_small_mode() {
  const char* v = std::getenv("CK_TEST_SMALL");
  return v != nullptr && v[0] == '1';
}

inline int ck_test_result() {
  if (ck_failures() == 0) {
    std::printf("PASS\n");
    return 0;
  }
  std::printf("%d failure(s)\n", ck_failures());
  return 1;
}
