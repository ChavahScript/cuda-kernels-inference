// Tests of TESTING 5 (T5.1-T5.4, T5.6), from docs/SPEC.md and docs/TESTING.md only.
// No test is written yet: the executable reports "skipped" (exit 77) until it is.
#include "check.h"
#include "ck.h"

int main() {
  ck_require_gpu();
  std::fprintf(stderr, "SKIP: test_attention has no tests yet\n");
  return kSkip;
}
