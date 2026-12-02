// SPEC 5: naive and fused, B=4 H=16 D=64, S 512..4096, causal 0/1; TFLOP/s.
// Writes the result file named by --out (SPEC 10). Not implemented yet (docs/PLAN.md).
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

int main(int argc, char** argv) {
  const std::string out = out_path(argc, argv);
  std::fprintf(stderr, "bench_attention: not implemented yet, %s not written\n", out.c_str());
  return 2;
}
