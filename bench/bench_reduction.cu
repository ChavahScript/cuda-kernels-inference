// SPEC 1: sum of 2^24, 2^26 and 2^28 uniform floats; GB/s (4n bytes) and % of copy bandwidth.
//   flock /tmp/gpu-timing.lock build/bench/bench_reduction --out results/reduction.json
// Needs results/bandwidth.json next to the output file (the 100 % of SPEC 7). The reduction
// only reads, so besides % of copy the row has pct_read, % of the read kernel of SPEC 7 (c),
// which is the ceiling T7.2 checks.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bench_util.h"
#include "ck.h"
#include "ref.h"

int main(int argc, char** argv) {
  ResultFile results(argc, argv);
  const double copy_gbps = copy_bandwidth_gbps(results.dir());
  const double read_gbps = bandwidth_gbps(results.dir(), "read_kernel");
  L2Flusher flusher;
  cudaStream_t s = nullptr;
  int exit_code = 0;

  for (const int log2n : {24, 26, 28}) {
    const int64_t n = int64_t(1) << log2n;
    std::vector<float> x(static_cast<size_t>(n));
    Rng rng(1100 + log2n);
    double ref = 0.0, abs_sum = 0.0;
    for (auto& v : x) {
      v = static_cast<float>(rng.uniform(-1.0, 1.0));
      ref += v;
      abs_sum += std::fabs(v);
    }
    DevBuf<float> dx(x.size()), out(1);
    dx.upload(x);
    std::vector<float>().swap(x);  // free the host copy
    const size_t ws_bytes = ck_reduce_sum_f32_workspace_bytes(n);
    DevBuf<unsigned char> ws(ws_bytes);
    auto launch = [&] { ck_reduce_sum_f32(dx.get(), n, out.get(), ws.get(), ws_bytes, s); };

    // Check once against the fp64 sum with the tolerance of SPEC 1 (T7.3).
    launch();
    CK_CUDA_CHECK(cudaStreamSynchronize(s));
    const float got = out.download()[0];
    const bool ok = std::fabs(got - ref) <= 1e-5 * abs_sum + 1e-30;

    Row row;
    row.kernel = "reduce_sum";
    row.dtype = "f32";
    row.shape = std::to_string(n);
    row.t = time_kernel(launch, s, 10, 50, &flusher);
    row.l2_flushed = true;
    row.checked = ok;
    row.gbps = gbps_of(4.0 * static_cast<double>(n), row.t.median_ms);
    row.pct_copy = 100.0 * row.gbps / copy_gbps;
    row.pct_read = 100.0 * row.gbps / read_gbps;
    std::printf("reduce_sum n=2^%d: %.1f GB/s = %.1f %% of copy, %.1f %% of read (median %.3f ms, checked %d)\n",
                log2n, row.gbps, row.pct_copy, row.pct_read, row.t.median_ms, ok);
    if (row.pct_read > 105.0) {  // T7.2 (a read-only kernel is held to the read kernel)
      std::fprintf(stderr, "T7.2 FAILED: %.1f %% of the read kernel; the byte count or the flush is wrong\n", row.pct_read);
      exit_code = 4;
    }
    results.add(row);
  }
  results.write();
  return exit_code;
}
