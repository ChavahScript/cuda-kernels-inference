// SPEC 7: cudaMemcpy D2D and a float4 copy kernel, 64 MiB, 256 MiB, 1 GiB.
// Writes the result file named by --out (SPEC 10). Not implemented yet (docs/PLAN.md).
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

int main(int argc, char** argv) {
  const std::string out = out_path(argc, argv);
  std::fprintf(stderr, "bench_bandwidth: not implemented yet, %s not written\n", out.c_str());
  return 2;
}
