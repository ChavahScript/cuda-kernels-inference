// Tests of TESTING 4 (T4.0-T4.4, T4.7), from docs/SPEC.md and docs/TESTING.md only.
// No test is written yet: the executable reports "skipped" (exit 77) until it is.
#include "check.h"
#include "ck.h"

int main() {
  ck_require_gpu();
  std::fprintf(stderr, "SKIP: test_gemm has no tests yet\n");
  return kSkip;
}
