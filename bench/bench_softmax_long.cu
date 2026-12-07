// SPEC 14: the long-row softmax (rows split across blocks), fp32 and fp16, at 2048x32768,
// 256x262144, 64x1048576 and 16x4194304; in the same run, SPEC 2's one-block kernel at 2048x32768,
// the only one of these shapes within its limits. Bytes moved = 2*rows*cols*sizeof(dtype); GB/s
// and % of copy bandwidth (SPEC 6).
//   flock /tmp/gpu-timing.lock build/bench/bench_softmax_long --out results/locked/softmax-long.json
// Needs bandwidth.json next to the output file (the 100 % of SPEC 7).
#include <cstdio>
#include <string>
#include <vector>

#include "bench_util.h"
#include "ck.h"
#include "ref.h"

namespace {

struct Shape {
  int rows, cols;
};

enum class Version { SplitRows, OneBlock };

template <typename T>
T make(float v);
template <>
float make<float>(float v) { return v; }
template <>
__half make<__half>(float v) { return f2h(v); }

template <typename T>
int run(Version version, const T* x, T* y, int rows, int cols, void* ws, size_t ws_bytes,
        cudaStream_t s) {
  if constexpr (sizeof(T) == 2) {
    if (version == Version::SplitRows) return ck_softmax_long_f16(x, y, rows, cols, ws, ws_bytes, s);
    return ck_softmax_rows_f16(x, y, rows, cols, s);
  } else {
    if (version == Version::SplitRows) return ck_softmax_long_f32(x, y, rows, cols, ws, ws_bytes, s);
    return ck_softmax_rows_f32(x, y, rows, cols, s);
  }
}

// One row of the result file: `input` (N(0,1), the `normal` class) rounded to T.
template <typename T>
void bench(Version version, const Shape& sh, const std::vector<float>& input, ResultFile& results,
           double copy_gbps, L2Flusher& flusher, int* exit_code) {
  constexpr bool kHalf = sizeof(T) == 2;
  const bool split = version == Version::SplitRows;
  const size_t n = static_cast<size_t>(sh.rows) * sh.cols;
  std::vector<T> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = make<T>(input[i]);
  DevBuf<T> dx(n), dy(n);
  dx.upload(x);
  const size_t ws_bytes = ck_softmax_long_workspace_bytes(sh.rows, sh.cols);
  DevBuf<unsigned char> ws(ws_bytes);
  cudaStream_t s = nullptr;
  int status = 0;
  auto launch = [&] {
    status |= run<T>(version, dx.get(), dy.get(), sh.rows, sh.cols, ws.get(), ws_bytes, s);
  };

  // Check once (T7.3): 16 sampled rows against the fp64 key, with the tolerances of the
  // version's section (SPEC 14 for split rows, SPEC 2 for one block). y starts as NaN bytes.
  CK_CUDA_CHECK(cudaMemset(dy.get(), 0xFF, n * sizeof(T)));
  launch();
  CK_CUDA_CHECK(cudaStreamSynchronize(s));
  const double atol = split ? (kHalf ? 0x1p-24 : 1e-30) : (kHalf ? 1e-4 : 1e-6);
  const double rtol = kHalf ? 2e-3 : 1e-5;
  const int failures_before = ck_failures();
  for (int r : sample_rows(sh.rows, 16)) {
    const size_t first = static_cast<size_t>(r) * sh.cols;
    std::vector<T> row_in(x.begin() + first, x.begin() + first + sh.cols);
    std::vector<T> row_out(sh.cols);
    CK_CUDA_CHECK(cudaMemcpy(row_out.data(), dy.get() + first, sh.cols * sizeof(T),
                             cudaMemcpyDeviceToHost));
    char what[80];
    std::snprintf(what, sizeof what, "softmax %s row %d of %dx%d", split ? "split" : "one-block",
                  r, sh.rows, sh.cols);
    check_close(what, to_double(row_out), softmax_ref(to_double(row_in), 1, sh.cols), atol, rtol);
  }
  const bool ok = ck_failures() == failures_before && status == 0;

  Row row;
  row.kernel = "softmax";
  row.version = split ? "split_rows" : "one_block";
  row.dtype = kHalf ? "f16" : "f32";
  row.shape = std::to_string(sh.rows) + "x" + std::to_string(sh.cols);
  row.t = time_kernel(launch, s, 10, 50, &flusher);
  row.l2_flushed = true;
  row.checked = ok && status == 0;  // a failed launch while timing also unchecks the row
  row.gbps = gbps_of(2.0 * n * sizeof(T), row.t.median_ms);
  row.pct_copy = 100.0 * row.gbps / copy_gbps;
  std::printf("softmax %-10s %s %-11s %7.1f GB/s = %5.1f %% of copy (median %.3f ms, checked %d)\n",
              row.version.c_str(), row.dtype.c_str(), row.shape.c_str(), row.gbps, row.pct_copy,
              row.t.median_ms, row.checked);
  // T7.2: above 105 % of copy is an error unless the output fits in the L2 (SPEC 7). No SPEC 14
  // benchmark shape has an output that small.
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
  const Shape shapes[] = {{2048, 32768}, {256, 262144}, {64, 1048576}, {16, 4194304}};
  for (int i = 0; i < 4; ++i) {
    const Shape& sh = shapes[i];
    Rng rng(1400 + i);
    std::vector<float> input(static_cast<size_t>(sh.rows) * sh.cols);
    for (auto& v : input) v = static_cast<float>(rng.normal());
    bench<float>(Version::SplitRows, sh, input, results, copy_gbps, flusher, &exit_code);
    bench<__half>(Version::SplitRows, sh, input, results, copy_gbps, flusher, &exit_code);
    if (sh.cols <= 65536) {  // SPEC 2's limit
      bench<float>(Version::OneBlock, sh, input, results, copy_gbps, flusher, &exit_code);
      bench<__half>(Version::OneBlock, sh, input, results, copy_gbps, flusher, &exit_code);
    }
  }
  results.write();
  return exit_code != 0 ? exit_code : (ck_failures() != 0 ? 1 : 0);
}
