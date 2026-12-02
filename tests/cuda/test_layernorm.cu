// Tests of TESTING 3 (T3.1-T3.4, T3.6), from docs/SPEC.md and docs/TESTING.md only.
// No test is written yet: the executable reports "skipped" (exit 77) until it is.
#include "check.h"
#include "ck.h"

int main() {
  ck_require_gpu();
  std::fprintf(stderr, "SKIP: test_layernorm has no tests yet\n");
  return kSkip;
}
