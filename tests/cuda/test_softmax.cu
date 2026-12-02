// Tests of TESTING 2 (T2.1-T2.4, T2.6), from docs/SPEC.md and docs/TESTING.md only.
// No test is written yet: the executable reports "skipped" (exit 77) until it is.
#include "check.h"
#include "ck.h"

int main() {
  ck_require_gpu();
  std::fprintf(stderr, "SKIP: test_softmax has no tests yet\n");
  return kSkip;
}
