// SPEC 2: row softmax, fp32 and fp16, at 8192x1024, 8192x4096, 2048x32768, 65536x256.
// Bytes moved = 2*rows*cols*sizeof(dtype); GB/s and % of copy bandwidth.
//   flock /tmp/gpu-timing.lock build/bench/bench_softmax --out results/softmax.json
// Needs results/bandwidth.json next to the output file (the 100 % of SPEC 7).
#include <cstdio>
#include <vector>

#include "bench_util.h"
#include "ck.h"
#include "ref.h"

namespace {

struct Shape {
  int rows, cols;
};

template <typename T>
T make(float v);
template <>
float make<float>(float v) { return v; }
template <>
__half make<__half>(float v) { return f2h(v); }

template <typename T>
int run_softmax(const T* x, T* y, int rows, int cols, cudaStream_t s) {
  if constexpr (sizeof(T) == 2) return ck_softmax_rows_f16(x, y, rows, cols, s);
  else return ck_softmax_rows_f32(x, y, rows, cols, s);
}

template <typename T>
void bench_shape(const Shape& sh, ResultFile& results, double copy_gbps, L2Flusher& flusher,
                 int* exit_code) {
  constexpr bool kHalf = sizeof(T) == 2;
  const size_t n = static_cast<size_t>(sh.rows) * sh.cols;
  Rng rng(1200 + sh.cols);
  std::vector<T> x(n);
  for (auto& v : x) v = make<T>(static_cast<float>(rng.normal()));  // `normal` class
  DevBuf<T> dx(n), dy(n);
  dx.upload(x);
  cudaStream_t s = nullptr;
  auto launch = [&] { run_softmax<T>(dx.get(), dy.get(), sh.rows, sh.cols, s); };

  // Check once (T7.3): 16 sampled rows against the fp64 key, SPEC 2 tolerances.
  launch();
  CK_CUDA_CHECK(cudaStreamSynchronize(s));
  const int failures_before = ck_failures();
  for (int r : sample_rows(sh.rows, 16)) {
    std::vector<T> row_in(x.begin() + static_cast<size_t>(r) * sh.cols,
                          x.begin() + static_cast<size_t>(r + 1) * sh.cols);
    std::vector<T> row_out(sh.cols);
    CK_CUDA_CHECK(cudaMemcpy(row_out.data(), dy.get() + static_cast<size_t>(r) * sh.cols,
                             sh.cols * sizeof(T), cudaMemcpyDeviceToHost));
    char what[64];
    std::snprintf(what, sizeof what, "softmax row %d of %dx%d", r, sh.rows, sh.cols);
    check_close(what, to_double(row_out), softmax_ref(to_double(row_in), 1, sh.cols),
                kHalf ? 1e-4 : 1e-6, kHalf ? 2e-3 : 1e-5);
  }
  const bool ok = ck_failures() == failures_before;

  Row row;
  row.kernel = "softmax";
  row.dtype = kHalf ? "f16" : "f32";
  row.shape = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
  row.t = time_kernel(launch, s, 10, 50, &flusher);
  row.l2_flushed = true;
  row.checked = ok;
  row.gbps = gbps_of(2.0 * n * sizeof(T), row.t.median_ms);
  row.pct_copy = 100.0 * row.gbps / copy_gbps;
  std::printf("softmax %s %-11s %7.1f GB/s = %5.1f %% of copy (median %.3f ms, checked %d)\n",
              row.dtype.c_str(), row.shape.c_str(), row.gbps, row.pct_copy, row.t.median_ms, ok);
  // T7.2: above 105 % of copy is an error, unless the output fits in the L2 cache: then its
  // writes can stay in L2 (write-back) and DRAM sees fewer bytes than counted (SPEC 7).
  row.output_fits_l2 = n * sizeof(T) < l2_cache_bytes();
  if (row.pct_copy > 105.0) {
    if (row.output_fits_l2) {
      std::printf("  note: above 105 %% of copy, output fits in L2 (SPEC 7, row marked output_fits_l2)\n");
    } else {
      std::fprintf(stderr, "T7.2 FAILED: %.1f %% of copy\n", row.pct_copy);
      *exit_code = 4;
    }
  }
  results.add(row);
}

}  // namespace

int main(int argc, char** argv) {
  ResultFile results(argc, argv);
  const double copy_gbps = copy_bandwidth_gbps(results.dir());
  L2Flusher flusher;
  int exit_code = 0;
  for (const Shape sh : {Shape{8192, 1024}, Shape{8192, 4096}, Shape{2048, 32768}, Shape{65536, 256}}) {
    bench_shape<float>(sh, results, copy_gbps, flusher, &exit_code);
    bench_shape<__half>(sh, results, copy_gbps, flusher, &exit_code);
  }
  results.write();
  return exit_code != 0 ? exit_code : (ck_failures() != 0 ? 1 : 0);
}
