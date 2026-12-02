// SPEC 1: sum of 2^24, 2^26, 2^28 floats; GB/s and % of copy bandwidth.
// Writes the result file named by --out (SPEC 10). Not implemented yet (docs/PLAN.md).
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

int main(int argc, char** argv) {
  const std::string out = out_path(argc, argv);
  std::fprintf(stderr, "bench_reduction: not implemented yet, %s not written\n", out.c_str());
  return 2;
}
