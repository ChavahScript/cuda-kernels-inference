// SPEC 2: row softmax fp32 and fp16 at the benchmark shapes; GB/s and % of copy bandwidth.
// Writes the result file named by --out (SPEC 10). Not implemented yet (docs/PLAN.md).
#include <cstdio>

#include "bench_util.h"
#include "ck.h"

int main(int argc, char** argv) {
  const std::string out = out_path(argc, argv);
  std::fprintf(stderr, "bench_softmax: not implemented yet, %s not written\n", out.c_str());
  return 2;
}
