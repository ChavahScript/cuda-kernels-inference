// SPEC 4: versions 1-4 and cuBLAS at the benchmark shapes; TFLOP/s and % of cuBLAS.
// Writes the result file named by --out (SPEC 10). Not implemented yet (docs/PLAN.md).
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

int main(int argc, char** argv) {
  const std::string out = out_path(argc, argv);
  std::fprintf(stderr, "bench_gemm: not implemented yet, %s not written\n", out.c_str());
  return 2;
}
